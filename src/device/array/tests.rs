//! Tests for the tile array module.

use super::*;

#[test]
fn phoenix_column_zero_is_dpu_only_without_a_shim() {
    let array = TileArray::npu1();
    assert_eq!(array.cols(), 5);
    assert_eq!(array.rows(), 6);
    assert_eq!(array.iter().count(), 29);
    assert!(array.get(0, 0).is_none());
    assert!(array.get(0, 1).unwrap().is_mem());
    assert!(array.get(0, 2).unwrap().is_compute());
    assert!(array.get(0, 5).unwrap().is_compute());
    assert!(array.get(1, 0).unwrap().is_shim());
    assert!(array.get(1, 1).unwrap().is_mem());
    assert!(array.get(1, 2).unwrap().is_compute());
    assert!(array.get(4, 5).unwrap().is_compute());

    let (shim, mem, compute) = array.count_by_type();
    assert_eq!(shim, 4);
    assert_eq!(mem, 5);
    assert_eq!(compute, 20);
}

#[test]
fn test_tile_access() {
    let mut array = TileArray::npu1();

    // Access by coordinates
    let tile = array.get(1, 2).unwrap();
    assert_eq!(tile.col, 1);
    assert_eq!(tile.row, 2);
    assert!(tile.is_compute());

    // Modify tile
    let tile = array.get_mut(1, 2).unwrap();
    tile.core.pc = 0x100;
    assert_eq!(array.tile(1, 2).core.pc, 0x100);
}

#[test]
fn test_out_of_bounds() {
    let array = TileArray::npu1();
    assert!(array.get(10, 0).is_none());
    assert!(array.get(0, 10).is_none());
}

/// Column reset (AIE_Tile_Column_Reset assert edge) clears the state of
/// every non-shim tile in the column -- core, locks, DMA -- but preserves
/// tile memory and leaves the shim row and other columns untouched.
#[test]
fn reset_column_clears_nonshim_state_preserves_memory_and_isolates_columns() {
    let mut array = TileArray::npu1();

    // Stamp recognizable state into column 2: a compute tile (row 2), the
    // mem tile (row 1), plus a memory marker that must survive the reset.
    {
        let t = array.get_mut(2, 2).unwrap();
        t.core.pc = 0x200;
        t.locks[0].value = 7;
        assert!(t.write_data_u32(0x40, 0xDEAD_BEEF));
    }
    array.get_mut(2, 1).unwrap().locks[0].value = 4;

    // A different column must be entirely unaffected.
    {
        let t = array.get_mut(1, 2).unwrap();
        t.core.pc = 0x111;
        t.locks[0].value = 5;
    }
    array.reset_column(2);

    // Column 2 non-shim tiles: state cleared, memory preserved.
    let t = array.get(2, 2).unwrap();
    assert_eq!(t.core.pc, 0, "compute core PC reset to boot state");
    assert_eq!(t.locks[0].value, 0, "compute lock reset to boot state");
    assert_eq!(t.read_data_u32(0x40), Some(0xDEAD_BEEF), "data memory preserved across reset");
    assert_eq!(array.get(2, 1).unwrap().locks[0].value, 0, "mem-tile lock reset");

    // Other column untouched.
    assert_eq!(array.get(1, 2).unwrap().core.pc, 0x111, "other column core untouched");
    assert_eq!(array.get(1, 2).unwrap().locks[0].value, 5, "other column lock untouched");
}

#[test]
fn test_tile_types() {
    let array = TileArray::npu1();

    // Shim tiles at row 0
    assert!(array.tile(1, 0).is_shim());
    assert!(array.tile(4, 0).is_shim());

    // Mem tiles at row 1
    assert!(array.tile(1, 1).is_mem());
    assert!(array.tile(4, 1).is_mem());

    // Compute tiles at rows 2-5
    assert!(array.tile(1, 2).is_compute());
    assert!(array.tile(4, 5).is_compute());
}

#[test]
fn test_compute_tile_iteration() {
    let array = TileArray::npu1();
    let compute_count = array.compute_tiles().count();
    assert_eq!(compute_count, 20);
}

#[test]
fn test_reset() {
    let mut array = TileArray::npu1();

    // Modify some state
    array.tile_mut(1, 2).core.pc = 0x1000;
    array.tile_mut(1, 2).locks[0].value = 5;

    // Reset
    array.reset();

    // Verify reset
    assert_eq!(array.tile(1, 2).core.pc, 0);
    assert_eq!(array.tile(1, 2).locks[0].value, 0);
}

// === DMA Engine Integration Tests ===

#[test]
fn test_dma_engine_creation() {
    let array = TileArray::npu1();

    // Dense backing remains parallel, while the topology hole is inaccessible.
    assert_eq!(array.dma_engines.len(), array.tiles.len());
    assert_eq!(array.dma_engines.len(), 30);
    assert_eq!(array.iter().count(), 29);
    assert!(array.dma_engine(0, 0).is_none());

    // Compute tile (row 2+) should have 4 channels
    let engine = array.dma_engine(1, 2).unwrap();
    assert_eq!(engine.num_channels(), 4);

    // Memory tile (row 1) should have 12 channels
    let engine = array.dma_engine(1, 1).unwrap();
    assert_eq!(engine.num_channels(), 12);
}

#[test]
fn test_dma_engine_access() {
    let mut array = TileArray::npu1();

    // Get mutable engine and configure it
    let engine = array.dma_engine_mut(2, 3).unwrap();
    assert_eq!(engine.col, 2);
    assert_eq!(engine.row, 3);
}

#[test]
fn test_tile_and_dma() {
    let mut array = TileArray::npu1();

    // Get both tile and DMA engine
    let (tile, engine) = array.tile_and_dma(3, 4).unwrap();
    assert_eq!(tile.col, 3);
    assert_eq!(tile.row, 4);
    assert_eq!(engine.col, 3);
    assert_eq!(engine.row, 4);
}

#[test]
fn test_no_active_dma_initially() {
    let array = TileArray::npu1();
    assert!(!array.any_dma_active());
}

#[test]
fn test_any_dma_active_includes_queued_tasks() {
    // A channel with FSM=Idle but a queued task must report active --
    // otherwise TDR's quiescent / natural-completion path can fire while
    // work is still pending (sibling fix to d1b76d2's Phase-5 tick).
    use crate::device::dma::BdConfig;

    let mut array = TileArray::npu1();
    assert!(!array.any_dma_active(), "fresh array reports no DMA");

    let engine = array.dma_engine_mut(1, 2).unwrap();
    engine.configure_bd(0, BdConfig::simple_1d(0x100, 32)).unwrap();
    engine.enqueue_task(2, 0, 0, false);
    // FSM has NOT been stepped yet -- channel is Idle with a queued task.

    assert!(array.any_dma_active(), "queued task on Idle FSM must register as active");
}

#[test]
fn test_dma_reset() {
    use crate::device::dma::BdConfig;

    let mut array = TileArray::npu1();

    // Configure and start a DMA transfer
    let engine = array.dma_engine_mut(1, 2).unwrap();
    engine.configure_bd(0, BdConfig::simple_1d(0x100, 32)).unwrap();
    engine.start_channel(0, 0).unwrap();
    assert!(engine.channel_active(0));

    // Reset should clear it
    array.reset();
    let engine = array.dma_engine(1, 2).unwrap();
    assert!(!engine.any_channel_active());
}

// === Clock Control Gate Tests ===

/// When the DMA module is clock-gated (column active, but MCC bit 1 clear on a
/// compute tile), `step_dma` must return `None` rather than running the engine.
#[test]
fn module_gate_skips_dma_when_dma_module_gated() {
    use crate::device::clock_control::ModuleKind;
    let mut array = TileArray::npu1();

    // Ungate column 2 (write to Column_Clock_Control at shim row 0).
    array.clock_mut().write_register(2, 0, 0x000FFF20, 0x1);

    // Write MCC for compute tile (col=2, row=3): Core only (bit 2), no DMA (bit 1).
    array.clock_mut().write_register(2, 3, 0x00060000, 1 << 2);

    assert!(array.clock().is_module_active(2, 3, ModuleKind::Core), "Core must be active");
    assert!(!array.clock().is_module_active(2, 3, ModuleKind::Dma), "Dma must be gated");

    // With no BDs configured, an active-DMA tile returns Some(DmaResult) and a
    // gated tile must return None.
    let mut host = crate::device::host_memory::HostMemory::new();
    let result = array.step_dma(2, 3, &mut host);
    assert!(result.is_none(), "step_dma must return None when DMA module is clock-gated, got {:?}", result);
}

/// When the StreamSwitch module is clock-gated, `step_tile_switches` must not
/// forward any words for that tile.  We seed a word on a slave port and verify
/// it is NOT forwarded to the master when SS is gated.
#[test]
fn module_gate_skips_ss_when_ss_module_gated() {
    use crate::device::clock_control::ModuleKind;

    let mut array = TileArray::npu1();

    // Ungate column 1.
    array.clock_mut().write_register(1, 0, 0x000FFF20, 0x1);

    // Gate the stream switch on compute tile (col=1, row=2): Core+DMA active, SS gated.
    // MCC bit 2 = Core, bit 1 = Memory/DMA, bit 0 = SS.  Set bits 2+1, clear bit 0.
    array.clock_mut().write_register(1, 2, 0x00060000, (1 << 2) | (1 << 1));

    assert!(!array.clock().is_module_active(1, 2, ModuleKind::StreamSwitch), "SS must be gated");

    // Seed a word on the core slave port (port 0) of that tile.
    let idx = array.tile_index(1, 2);
    array.tiles[idx]
        .stream_switch
        .slaves
        .first_mut()
        .expect("compute tile must have at least one slave port")
        .push(0xDEAD_BEEF);

    // Configure a local route from slave[0] -> master[0] so words would normally forward.
    array.tiles[idx].stream_switch.configure_local_route(0, 0);

    // Step tile switches: the SS-gated tile must not forward the seeded word.
    let forwarded = array.step_tile_switches();
    assert_eq!(forwarded, 0, "SS-gated tile must not forward any words");

    // The word must still be in the slave FIFO.
    assert!(
        !array.tiles[idx].stream_switch.slaves[0].is_empty(),
        "word must remain in slave FIFO when SS is gated"
    );
}

// === Cascade Routing Tests ===

fn south_link(array: &mut TileArray) {
    // (1,3) -> (1,2). cascade_input_dir: 0=North, 1=West; cascade_output_dir: 0=South, 1=East.
    array.clock_mut().ungate_all();
    array.tile_mut(1, 3).cascade_input_dir = 0;
    array.tile_mut(1, 3).cascade_output_dir = 0;
    array.tile_mut(1, 2).cascade_input_dir = 0;
    array.tile_mut(1, 2).cascade_output_dir = 0;
}

/// A word written in cycle t is readable at the consumer from t + 2: the routing at the end of
/// cycle t moves it into transit, the routing at the end of t + 1 into the SCD.
#[test]
fn test_cascade_route_south_takes_two_cycles() {
    let mut array = TileArray::npu1();
    south_link(&mut array);
    let data = [0xAAu64, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF, 0x11, 0x22];
    array.tile_mut(1, 3).push_cascade_output(data);

    array.route_cascade(); // end of cycle t
    assert!(!array.tile(1, 3).has_cascade_output());
    assert!(!array.tile(1, 2).has_cascade_input(), "not readable in t + 1");
    assert_eq!(array.tile(1, 2).cascade_inbound_occupancy(), 1);

    array.route_cascade(); // end of cycle t + 1
    assert_eq!(array.tile_mut(1, 2).pop_cascade_input().unwrap(), data);
}

#[test]
fn test_cascade_route_east() {
    let mut array = TileArray::npu1();
    array.clock_mut().ungate_all();
    array.tile_mut(1, 3).cascade_input_dir = 0; // North
    array.tile_mut(1, 3).cascade_output_dir = 1; // East
    array.tile_mut(2, 3).cascade_input_dir = 1; // West
    array.tile_mut(2, 3).cascade_output_dir = 0; // South
    assert_eq!(array.cascade_consumer_of(1, 3), Some((2, 3)));

    let data = [1u64, 2, 3, 4, 5, 6, 7, 8];
    array.tile_mut(1, 3).push_cascade_output(data);
    array.route_cascade();
    array.route_cascade();
    assert!(!array.tile(1, 3).has_cascade_output());
    assert_eq!(array.tile_mut(2, 3).pop_cascade_input().unwrap(), data);
}

/// The producer's credit check counts every word in the link (transit and SCD) once the
/// coordinator has refreshed the downstream occupancy; a pop frees the slot at once.
#[test]
fn test_cascade_credit_counts_words_in_transit_and_frees_on_pop() {
    let mut array = TileArray::npu1();
    south_link(&mut array);
    array
        .tile_mut(1, 3)
        .push_cascade_output([1; xdna_archspec::aie2::CASCADE_WORDS]);
    array.route_cascade();
    array.refresh_cascade_occupancy(1, 3);
    assert!(!array.tile(1, 3).cascade_output_full(), "one word in transit leaves room");
    array
        .tile_mut(1, 3)
        .push_cascade_output([2; xdna_archspec::aie2::CASCADE_WORDS]);
    assert!(array.tile(1, 3).cascade_output_full(), "transit + MCD = 2");
    array.route_cascade();
    array.refresh_cascade_occupancy(1, 3);
    assert!(array.tile(1, 3).cascade_output_full());

    // The consumer takes the first word; the same cycle's refresh frees the slot.
    assert_eq!(array.tile_mut(1, 2).pop_cascade_input().unwrap()[0], 1);
    array.refresh_cascade_occupancy(1, 3);
    assert!(!array.tile(1, 3).cascade_output_full());
}

/// Total buffering between a producer's MCD write and the consumer's SCD read
/// is 2 words on silicon (harness depth probe, see `CASCADE_TOTAL_DEPTH`): with
/// the consumer never reading, exactly two writes are accepted and the third
/// stalls, however the link is clocked in between.
#[test]
fn test_cascade_total_buffering_is_two_words() {
    let mut array = TileArray::npu1();
    south_link(&mut array);

    let mut accepted = 0;
    for attempt in 0..16u64 {
        array.refresh_cascade_occupancy(1, 3);
        if !array.tile(1, 3).cascade_output_full() {
            array
                .tile_mut(1, 3)
                .push_cascade_output([attempt; xdna_archspec::aie2::CASCADE_WORDS]);
            accepted += 1;
        }
        array.route_cascade();
    }
    assert_eq!(accepted, 2);

    // Words come out in write order.
    assert_eq!(array.tile_mut(1, 2).pop_cascade_input().unwrap()[0], 0);
    assert_eq!(array.tile_mut(1, 2).pop_cascade_input().unwrap()[0], 1);
}

#[test]
fn test_cascade_direction_mismatch_no_route() {
    let mut array = TileArray::npu1();

    // Source outputs South, but destination expects West (mismatch)
    array.tile_mut(1, 3).cascade_input_dir = 0;
    array.tile_mut(1, 3).cascade_output_dir = 0; // South
    array.tile_mut(1, 2).cascade_input_dir = 1; // West (wrong!)
    array.tile_mut(1, 2).cascade_output_dir = 0;

    let data = [99u64; xdna_archspec::aie2::CASCADE_WORDS];
    array.tile_mut(1, 3).push_cascade_output(data);

    array.route_cascade();
    array.route_cascade();

    // No transfer because directions don't match
    assert_eq!(array.cascade_consumer_of(1, 3), None);
    assert!(array.tile(1, 3).has_cascade_output());
    assert!(!array.tile(1, 2).has_cascade_input());
}

/// OP_READ response injection: handle_read_registers queues response
/// words, drain_ctrl_responses pushes them into the TileCtrl slave
/// port's FIFO across multiple drain cycles.
#[test]
fn test_handle_read_registers_injects_response() {
    use crate::device::stream_switch::{PacketHeader, PortType};

    let mut array = TileArray::npu1();

    // Use compute tile at (2,3)
    let col: u8 = 2;
    let row: u8 = 3;

    // Pre-populate 4 consecutive data memory locations with known values.
    // Uses write_data_u32 to match how cores actually write data memory.
    let base_offset: u32 = 0x440;
    let values = [0xAAAA_0001u32, 0xBBBB_0002, 0xCCCC_0003, 0xDDDD_0004];
    for (i, &val) in values.iter().enumerate() {
        array
            .tile_mut(col, row)
            .write_data_u32((base_offset + (i as u32) * 4) as usize, val);
    }

    // Verify the TileCtrl slave port exists (port 3 on compute tiles)
    let ctrl_slave_idx = array
        .tile(col, row)
        .stream_switch
        .tile_ctrl_slave_port()
        .expect("compute tile should have TileCtrl slave port");
    assert!(
        matches!(
            array.tile(col, row).stream_switch.slave(ctrl_slave_idx).unwrap().port_type,
            PortType::TileCtrl,
        ),
        "slave port at ctrl index should be TileCtrl"
    );

    // Call handle_read_registers with response_id=5, count=4
    let response_id: u8 = 5;
    let count: u8 = 4;
    let ok = array.handle_read_registers(col, row, base_offset, count, response_id);
    assert!(ok, "handle_read_registers should succeed");

    // Response words are queued, not yet in the FIFO
    assert_eq!(
        array.tile(col, row).pending_ctrl_response.len(),
        5,
        "pending buffer should have header + 4 data words"
    );

    // The response leaves the queue one word a cycle into the TileCtrl slave port.
    let words = ctrl_response_words(&mut array, col, row);
    assert_eq!(words.len(), 5, "header + 4 data words");
    let (header_word, header_tlast) = words[0];
    assert!(!header_tlast, "header should not have TLAST");

    let (decoded, parity_ok) = PacketHeader::decode(header_word);
    assert!(parity_ok, "packet header parity should be valid");
    assert_eq!(decoded.stream_id, response_id, "stream_id should equal response_id");
    assert_eq!(decoded.src_col, col, "src_col should match tile column");
    assert_eq!(decoded.src_row, row, "src_row should match tile row");

    for (i, &expected) in values.iter().enumerate() {
        let (data, tlast) = words[1 + i];
        assert_eq!(data, expected, "data word {} should match register value", i);
        assert_eq!(tlast, i == 3, "TLAST accompanies the final data word only");
    }
    assert!(array.tile(col, row).pending_ctrl_response.is_empty());
}

/// The words a tile's queued control response puts through its TileCtrl slave port, taking each as
/// it reaches the port's output (nothing routes the port on).
fn ctrl_response_words(array: &mut TileArray, col: u8, row: u8) -> Vec<(u32, bool)> {
    let idx = array.tile(col, row).stream_switch.tile_ctrl_slave_port().unwrap();
    let mut words = Vec::new();
    for _ in 0..20 {
        array.tile_mut(col, row).stream_switch.begin_routing_cycle();
        assert!(array.drain_ctrl_responses() <= 1, "one word a cycle");
        let slave = array.tile_mut(col, row).stream_switch.slave_mut(idx).unwrap();
        slave.advance();
        if let Some(w) = slave.pop_with_tlast() {
            words.push(w);
        }
    }
    words
}

/// OP_READ with count=1: queue + drain produces header + 1 data word,
/// where the data word has TLAST set.
#[test]
fn test_handle_read_registers_single_word() {
    let mut array = TileArray::npu1();

    let col: u8 = 1;
    let row: u8 = 2;
    let offset: u32 = 0x500;
    let expected: u32 = 0x1234_5678;
    array.tile_mut(col, row).write_data_u32(offset as usize, expected);

    let ok = array.handle_read_registers(col, row, offset, 1, 0);
    assert!(ok);

    let words = ctrl_response_words(&mut array, col, row);
    assert_eq!(words.len(), 2, "header + 1 data word");
    let (_, h_tlast) = words[0];
    assert!(!h_tlast, "header should not have TLAST when count > 0");
    let (data, d_tlast) = words[1];
    assert_eq!(data, expected);
    assert!(d_tlast, "single data word should have TLAST");
}

fn configure_tct_route_to_shim(array: &mut TileArray, col: u8, source_row: u8, controller_id: u8) {
    use xdna_archspec::aie2::stream_switch::{compute, mem_tile, shim};

    for row in (0..=source_row).rev() {
        let kind = array.tile(col, row).tile_kind;
        let slave = if row == source_row {
            array.tile(col, row).stream_switch.tile_ctrl_slave_port().unwrap()
        } else {
            match kind {
                TileKind::Compute => compute::NORTH_SLAVE_START as usize,
                TileKind::Mem => mem_tile::NORTH_SLAVE_START as usize,
                TileKind::ShimNoc | TileKind::ShimPl => shim::NORTH_SLAVE_START as usize,
            }
        };
        let master = match kind {
            TileKind::Compute => compute::SOUTH_MASTER_START as usize,
            TileKind::Mem => mem_tile::SOUTH_MASTER_START as usize,
            TileKind::ShimNoc | TileKind::ShimPl => shim::SOUTH_MASTER_START as usize,
        };
        let switch = &mut array.tile_mut(col, row).stream_switch;
        switch.slaves[slave].packet_enable = true;
        switch.configure_slave_slot(slave, 0, u32::from(controller_id) << 24 | 0x1f << 16 | 1 << 8);
        switch.configure_master_packet(master, 1 << 31 | 1 << 30 | 1 << 3);
    }
}

#[test]
fn phoenix_tct_packets_use_derived_actors_and_preserve_issue_order() {
    let mut array = TileArray::npu1();
    let dma = array.dma_engine_mut(1, 1).unwrap();
    dma.issue_task_token(0, 14); // memory-tile S2MM0 -> actor 1
    dma.issue_task_token(6, 3); // memory-tile MM2S0 -> actor 16

    assert_eq!(array.queue_phoenix_tct_packets(), 1);
    assert_eq!(array.queue_phoenix_tct_packets(), 1);
    assert_eq!(
        array.tile(1, 1).pending_ctrl_response.iter().copied().collect::<Vec<_>>(),
        vec![(0x8021_610e, true), (0x0021_7003, true)]
    );
}

#[test]
fn phoenix_tct_rejected_toolchain_channel_remains_dma_owned() {
    let mut array = TileArray::npu1();
    let dma = array.dma_engine_mut(1, 2).unwrap();
    dma.issue_task_token(3, 5); // compute MM2S1 has no toolchain actor

    assert_eq!(array.queue_phoenix_tct_packets(), 0);
    assert_eq!(array.dma_engine(1, 2).unwrap().task_token_count(), 1);
    assert!(array.tile(1, 2).pending_ctrl_response.is_empty());
}

#[test]
fn phoenix_nonshim_tct_reaches_egress_only_through_configured_route() {
    use crate::device::host_memory::HostMemory;

    let mut unrouted = TileArray::npu1();
    unrouted.clock_mut().ungate_all();
    unrouted.dma_engine_mut(1, 2).unwrap().issue_task_token(0, 1);
    assert_eq!(unrouted.queue_phoenix_tct_packets(), 1);
    let mut host_memory = HostMemory::new();
    for _ in 0..24 {
        unrouted.step_data_movement(&mut host_memory);
        assert!(unrouted.drain_phoenix_tct_egress().is_empty());
    }
    assert_eq!(unrouted.phoenix_tct_packets_in_flight(), 1);

    let mut routed = TileArray::npu1();
    routed.clock_mut().ungate_all();
    configure_tct_route_to_shim(&mut routed, 1, 2, 1);
    routed.dma_engine_mut(1, 2).unwrap().issue_task_token(0, 1);
    assert_eq!(routed.queue_phoenix_tct_packets(), 1);

    let mut landed = Vec::new();
    for _ in 0..24 {
        routed.step_data_movement(&mut host_memory);
        landed.extend(routed.drain_phoenix_tct_egress());
        if !landed.is_empty() {
            break;
        }
    }
    assert_eq!(landed, vec![(1, 0x0022_6001)]);
    assert_eq!(routed.phoenix_tct_packets_in_flight(), 0);
}

/// OP_READ for a non-existent tile should fail gracefully.
#[test]
fn test_handle_read_registers_bad_tile() {
    let mut array = TileArray::npu1();
    let ok = array.handle_read_registers(99, 99, 0x440, 4, 0);
    assert!(!ok, "should fail for out-of-bounds tile");
}

/// Parity handler errors (Second_Header_Parity) must latch the sticky
/// `pkt_handler_status` bit and continue -- NOT push `CtrlPacketAction::Error`
/// or populate `fatal_errors`. This exercises the full routing path through
/// `route_tile_switches_to_ctrl` to prove the fix, not a hand-set-bit.
///
/// Hardware ref: aie-rt xaiegbl_params.h:7761, AM025
/// `Tile_Control_Packet_Handler_Status` -- poll-only sticky, no interrupt/abort.
#[test]
fn parity_handler_error_is_sticky_continue_not_fatal() {
    use crate::device::control_packets::status::PktHandlerError;
    use crate::device::stream_switch::PortType;
    use crate::device::tile::CtrlPacketAction;
    use crate::device::host_memory::HostMemory;

    let mut array = TileArray::npu1();
    let col: u8 = 1;
    let row: u8 = 2; // compute tile

    // Build a header word with EVEN popcount so odd_parity_ok() returns false.
    // 0x00000101 = bits[8] + bits[0] = 2 set bits (even) -> SecondHeaderParity.
    // This matches build_test_header(0x101, 0, 0, 0) used in reassembler unit tests.
    let bad_parity_word: u32 = 0x0000_0101;
    assert_eq!(bad_parity_word.count_ones() % 2, 0, "word must have even popcount for parity failure");

    // Find the TileCtrl master port index (same search the routing fn uses).
    let tile_idx = array.tile_index(col, row);
    let ctrl_master_idx = array.tiles[tile_idx]
        .stream_switch
        .masters
        .iter()
        .position(|p| matches!(p.port_type, PortType::TileCtrl))
        .expect("compute tile must have a TileCtrl master port");

    // Push the parity-bad word directly onto the TileCtrl master port
    // with TLAST=false (a standalone header, no data beats expected).
    let pushed =
        array.tiles[tile_idx].stream_switch.masters[ctrl_master_idx].push_with_tlast(bad_parity_word, false);
    assert!(pushed, "test setup: TileCtrl master port must accept the word");

    // Run step_data_movement, which calls route_tile_switches_to_ctrl
    // internally and feeds the word to the tile's ctrl reassembler.
    let mut host_memory = HostMemory::new();
    array.step_data_movement(&mut host_memory);

    // Assert 1: SecondHeaderParity bit (0x2) latched in pkt_handler_status.
    let handler_status = array.tiles[tile_idx].pkt_handler_status;
    assert_ne!(
        handler_status & PktHandlerError::SecondHeaderParity.bit(),
        0,
        "SecondHeaderParity bit (0x2) must be latched in pkt_handler_status after a bad-parity header"
    );

    // Assert 2: No CtrlPacketAction::Error produced for the handler error.
    // (The structural-rejection Error arm is NOT triggered here -- this is a
    // parity error, not an opcode/length error, and must be sticky-continue.)
    let actions = array.drain_ctrl_packet_actions();
    let error_actions: Vec<_> = actions.iter().filter(|a| matches!(a, CtrlPacketAction::Error(_))).collect();
    assert!(
        error_actions.is_empty(),
        "HandlerError must NOT produce CtrlPacketAction::Error (sticky-continue); got: {:?}",
        error_actions
    );

    // Assert 3: fatal_errors is empty -- the engine would NOT abort.
    assert!(
        array.fatal_errors.is_empty(),
        "fatal_errors must be empty after a handler error (sticky-continue); got: {:?}",
        array.fatal_errors
    );
}

#[test]
fn has_pending_control_packet_is_control_specific() {
    // The hazard detector must fire ONLY on control-register-write packets being
    // delivered (TileCtrl master / reassembler / pending action), NOT on other
    // packet-switched traffic. Trace packets are also packet-switched (trace
    // unit -> shim DDR) but never touch the control delivery path; a broad
    // packet signal fired ~41x per traced tenant-4 run purely on trace traffic.
    let mut array = TileArray::npu1();
    assert!(!array.has_pending_control_packet(), "fresh array: no control packet pending");

    let col = 1u8;
    let row = 2u8;
    let tile_idx = array.tile_index(col, row);

    // A packet-switched word on a slave INPUT port (not the control delivery
    // path, which is the TileCtrl MASTER + reassembler) must NOT trip the
    // control-specific detector -- this stands in for trace traffic.
    {
        let ss = &mut array.tiles[tile_idx].stream_switch;
        let slave = ss.tile_ctrl_slave_port().expect("ctrl slave exists");
        ss.slave_mut(slave).unwrap().packet_enable = true;
        ss.configure_slave_slot(slave, 0, 0x0000_0100);
        ss.slave_mut(slave).unwrap().push(0x8000_0000);
    }
    assert!(
        !array.has_pending_control_packet(),
        "a packet not on the control delivery path (trace-like) must not trip the detector"
    );

    // A control word waiting at the TileCtrl MASTER port IS a pending control
    // packet -- this is the destination delivery point the reassembler drains.
    {
        let ss = &mut array.tiles[tile_idx].stream_switch;
        let ctrl_master = ss
            .masters
            .iter()
            .position(|p| matches!(p.port_type, crate::device::stream_switch::PortType::TileCtrl))
            .expect("compute tile must have a TileCtrl master port");
        ss.masters[ctrl_master].push(0x8000_0000);
    }
    assert!(
        array.has_pending_control_packet(),
        "a control word at the TileCtrl master port must register as a pending control packet"
    );
}

#[test]
fn tile_array_exposes_clock_controller_with_silicon_accurate_default() {
    // TileArray::npu1() is the existing test helper.
    let array = TileArray::npu1();
    // Default state: silicon-accurate, all columns gated.
    let cols = array.cols();
    for col in 0..cols {
        assert!(
            !array.clock().is_column_active(col),
            "col {} should be gated at TileArray construction",
            col
        );
    }
}

/// DMA_S2MM_n_MEMORY_BACKPRESSURE is "the ingress FIFO is full AND the stream is
/// offering a beat it cannot take". Both halves are load-bearing. When the
/// producer has drained -- no word waiting at the master port -- silicon
/// deasserts the event (no TVALID), however full the FIFO is and however long
/// the channel has been lock-stalled. The routing pass used to run its refusal
/// branch for every DMA master port whether or not that port held a word, so a
/// finished producer left the event asserted for the rest of the consumer's lock
/// stall: an inflated interval area on exactly the signal the HW comparison
/// measures.
#[test]
fn s2mm_backpressure_needs_a_beat_on_offer_not_just_a_full_fifo() {
    use crate::device::dma::BdConfig;
    use crate::device::host_memory::HostMemory;

    let mut array = TileArray::npu1();
    let mut host = HostMemory::new();
    array.clock_mut().write_register(2, 0, 0x000F_FF20, 0x1); // ungate col 2
    let idx = array.tile_index(2, 2);

    // S2MM ch0 waits on a lock nobody releases, so it never drains a word to
    // memory: the ingress fills and stays full.
    let cap = {
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x400, 4096).with_acquire(5, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.input_fifo_capacity()
    };
    for i in 0..cap {
        array.dma_engines[idx].push_stream_in(crate::device::dma::StreamData {
            data: 0xC0DE_0000 | i as u32,
            tlast: false,
            channel: 0,
        });
    }
    assert!(!array.dma_engines[idx].can_accept_stream_in_for_routing(0), "fixture: the ingress must be full");

    // The producer is done: nothing is queued at any master port of this tile.
    for m in &mut array.tiles[idx].stream_switch.masters {
        assert!(m.is_empty(), "fixture: no beat may be on offer");
    }

    array.step_data_movement(&mut host);

    assert!(
        !array.dma_engines[idx].s2mm_memory_backpressure(0),
        "a full ingress with NOTHING on offer is not backpressure -- HW deasserts (no TVALID)"
    );
}

#[test]
fn step_data_movement_skips_gated_columns_no_progress() {
    use crate::device::host_memory::HostMemory;
    let mut array = TileArray::npu1();
    let mut host = HostMemory::new();
    // All columns gated by default (silicon-accurate).
    // step_data_movement should report no DMA active and no streams active.
    let (dma_active, streams_active, words_routed) = array.step_data_movement(&mut host);
    assert!(!dma_active, "no DMA activity when all columns gated");
    assert!(!streams_active, "no stream activity when all columns gated");
    assert_eq!(words_routed, 0, "no words routed when all columns gated");
}

#[test]
fn step_data_movement_runs_ungated_columns() {
    use crate::device::host_memory::HostMemory;
    let mut array = TileArray::npu1();
    let mut host = HostMemory::new();
    // Ungate column 2. With no BDs programmed, still no DMA activity, but
    // the function must traverse col 2 without panicking.
    array.clock_mut().write_register(2, 0, 0x000F_FF20, 0x1);
    assert!(array.clock().is_column_active(2), "col 2 should be active after write");
    // Must not panic; exact return values don't matter with empty BDs.
    let _ = array.step_data_movement(&mut host);
}

/// A stuck destination must backpressure the source, and a word on the wire
/// holds a slot of the slave it is bound for: the destination takes exactly its
/// FIFO's capacity, nothing more (one more tile adds exactly one ext->ext
/// crossing's 8 words on silicon, R4-D3; the wire stores nothing).
///
/// Topology: compute tile (1,2) sends south to mem tile (1,1). The destination
/// slave has no onward route or DMA drain, so its FIFO fills and stays full.
/// The source master is replenished each cycle (simulating a DMA producer).
#[test]
fn inter_tile_wire_backpressures_source_when_dest_cannot_drain() {
    use crate::device::host_memory::HostMemory;
    use xdna_archspec::aie2::stream_switch::{compute, mem_tile};
    let mut array = TileArray::npu1();
    // Ungate all columns so step_data_movement's tile-switch passes (which
    // respect column gates) do not interfere with the inter-tile path
    // (propagate_inter_tile itself does not gate-check, but ungate_all
    // avoids latent surprises from the surrounding route_streams calls).
    array.clock_mut().ungate_all();

    // Compute tile at (1,2) sends south to the mem tile at (1,1). The dest
    // slave has no onward route or DMA drain configured, so its FIFO fills
    // and stays full, creating the backpressure condition under test.
    let src_col = 1u8;
    let src_row = 2u8;
    let src_master = compute::SOUTH_MASTER_START as usize;
    let dst_idx = array.tile_index(src_col, src_row - 1); // mem tile at row 1
    let dst_slave = mem_tile::NORTH_SLAVE_START as usize;
    let cap = array.tiles[dst_idx].stream_switch.slaves[dst_slave].capacity();

    let src_idx = array.tile_index(src_col, src_row);
    let crossing_depth = cap;
    let mut host = HostMemory::new();

    let mut max_committed = 0usize;
    for step in 0..64u32 {
        // Replenish the source master each cycle, simulating a DMA continuously
        // producing words. push_with_tlast returns false when the master FIFO
        // is full -- that is the expected backpressure signal and does not
        // indicate test-setup failure.
        array.tiles[src_idx].stream_switch.masters[src_master].push_with_tlast(step, false);

        array.step_data_movement(&mut host);

        // The wire stores nothing: what crossed is in the slave.
        let committed = array.tiles[dst_idx].stream_switch.slaves[dst_slave].occupancy();
        max_committed = max_committed.max(committed);
        assert!(
            committed <= crossing_depth,
            "step {}: inter-tile crossing over-absorbed past depth: buffered={} depth={}",
            step,
            committed,
            crossing_depth
        );
    }

    // The destination fills to its capacity and the source master keeps the rest.
    assert_eq!(
        max_committed, crossing_depth,
        "crossing did not commit its full depth: max_committed={} expected={} (cap={})",
        max_committed, crossing_depth, cap
    );

    // Once the crossing is full, subsequent source pushes cannot be admitted and
    // the master FIFO accumulates. Verify the master is non-empty, proving the
    // backpressure chain reached the producer.
    assert!(
        !array.tiles[src_idx].stream_switch.masters[src_master].is_empty(),
        "source master fully drained -- backpressure did not hold"
    );
}

/// Counterpart to the stuck-destination test: when the destination drains every
/// cycle, the crossing must NOT backpressure the source -- it sustains
/// continuous flow (the HW recv behaviour, PORT_RUNNING [16,16,16,16] through a
/// 6-deep crossing). This is the unit-level guard for the draining gate; the
/// integration proof (the contiguous [16,16,16,16] cadence) is the HW
/// re-validation capture, since the [4,4,..] throttle only emerges from the
/// realistic multi-pass drain timing.
///
/// Topology: compute (1,2) sends south to mem tile (1,1)'s north slave, which is
/// routed onward to a mem-tile south master that the test drains every cycle.
#[test]
fn inter_tile_crossing_flows_when_dest_drains() {
    use crate::device::host_memory::HostMemory;
    use xdna_archspec::aie2::stream_switch::{compute, mem_tile};

    let mut array = TileArray::npu1();
    array.clock_mut().ungate_all();

    let src_col = 1u8;
    let src_row = 2u8;
    let src_master = compute::SOUTH_MASTER_START as usize;
    let dst_idx = array.tile_index(src_col, src_row - 1);
    let dst_slave = mem_tile::NORTH_SLAVE_START as usize;
    // Route the destination slave onward to a mem-tile south master so it can
    // drain; the test pops that master every cycle (a steadily-draining sink).
    let drain_master = mem_tile::SOUTH_MASTER_START as usize;
    array.tiles[dst_idx]
        .stream_switch
        .configure_local_route(dst_slave, drain_master);

    let src_idx = array.tile_index(src_col, src_row);
    let mut host = HostMemory::new();

    // Push 1 word/cycle and measure delivery in two phases: a fill phase (the
    // pipeline latency front-loads, fewer words exit) and a steady-state phase
    // (the pipeline is full, so the draining destination receives ~1 word/cycle).
    // Measuring the steady-state RATE -- rather than a fixed-window total -- keeps
    // the assertion robust to the path's true AM020 latency. (The earlier
    // fixed-window `>=40 in 48` magic number was implicitly calibrated to the
    // pre-#140 double-advance bug, which halved the per-stage latency and so
    // drained the path ~2x too fast; with the corrected once-per-cycle advance
    // the ~16-deep path holds its full complement in flight.)
    let fill_cycles = 48u32;
    let steady_cycles = 48u32;
    let mut delivered_steady = 0usize;
    for step in 0..(fill_cycles + steady_cycles) {
        array.tiles[src_idx].stream_switch.masters[src_master].push_with_tlast(step, false);
        array.step_data_movement(&mut host);
        // The destination consumes its onward master every cycle.
        let mut this_cycle = 0usize;
        while array.tiles[dst_idx].stream_switch.masters[drain_master].pop().is_some() {
            this_cycle += 1;
        }
        if step >= fill_cycles {
            delivered_steady += this_cycle;
        }
    }

    // A steadily-draining destination must let the source flow continuously: the
    // source master must not back up (the producer keeps up)...
    assert!(
        array.tiles[src_idx].stream_switch.masters[src_master].occupancy() <= 1,
        "draining destination backpressured the source: master holds {} words",
        array.tiles[src_idx].stream_switch.masters[src_master].occupancy()
    );
    // ...and once the pipeline is full it must deliver at ~1 word/cycle (NOT a
    // depth-capped burst). Allow a couple cycles of slack for boundary effects.
    assert!(
        delivered_steady as u32 >= steady_cycles - 2,
        "draining destination under-delivered in steady state: {delivered_steady} words in \
         {steady_cycles} cycles (expected continuous ~1 word/cycle flow)"
    );
}

// === Core stream output into a full Core slave port ===

/// A core writing faster than the switch drains must back up in its own output buffer. The
/// router popped each beat before checking the Core slave port could take it, so every beat
/// past the slave's depth was dropped: the consumer never saw those words and any design that
/// streamed more than a handful of words from a core into a held sink wedged.
#[test]
fn core_stream_output_waits_in_its_buffer_when_the_core_slave_port_is_full() {
    let mut array = TileArray::npu1();
    array.clock_mut().ungate_all();
    let mut host = HostMemory::new();
    let idx = array.tile_index(1, 2);
    let capacity = array.tiles[idx].stream_switch.slaves[0].capacity();
    // no route: the slave port can only fill, never drain
    for w in 0..(capacity as u32 + 6) {
        array.tiles[idx].push_stream_output_beat(0, 0xA000 + w, w == capacity as u32 + 5);
    }
    for _ in 0..8 {
        array.step_data_movement(&mut host);
    }
    let slave = &array.tiles[idx].stream_switch.slaves[0];
    assert_eq!(slave.occupancy(), capacity, "the slave port filled");
    assert_eq!(array.tiles[idx].stream_output_len(0), 6, "the rest waits, none dropped");
    let first: Vec<u32> = slave.words().map(|(w, _)| w).collect();
    assert_eq!(first, (0..capacity as u32).map(|w| 0xA000 + w).collect::<Vec<_>>(), "in order");
}

/// The core's stream input is a finite buffer: a consumer that is not reading backpressures the
/// switch instead of absorbing the stream without bound. It used to take every word the Core
/// master port offered, so a held consumer never stalled its producer at all (silicon: 18 words
/// between a core and a core one tile away).
#[test]
fn core_stream_input_is_bounded_and_backpressures_the_switch() {
    let mut array = TileArray::npu1();
    array.clock_mut().write_register(1, 0, 0x000FFF20, 0x1); // ungate column 1
    let mut host = HostMemory::new();
    let idx = array.tile_index(1, 2);
    // core out -> slave 0 -> master 0 -> core in: a loopback through the switch
    array.tiles[idx].stream_switch.configure_local_route(0, 0);
    let mut sent = 0u32;
    for _ in 0..200 {
        if array.tiles[idx].stream_output_len(0) < 4 {
            array.tiles[idx].push_stream_output_beat(0, 0xB000 + sent, false);
            sent += 1;
        }
        array.step_data_movement(&mut host);
    }
    let held = array.tiles[idx].stream_input_len(0);
    assert_eq!(held, crate::device::tile::CORE_STREAM_INPUT_DEPTH, "the input buffer filled and stopped");
    // nothing was lost: every word sent is in the input buffer or still in flight upstream
    let sw = &array.tiles[idx].stream_switch;
    let in_flight = array.tiles[idx].stream_output_len(0)
        + sw.slaves.iter().map(|p| p.occupancy()).sum::<usize>()
        + sw.masters.iter().map(|p| p.occupancy()).sum::<usize>();
    assert_eq!(held + in_flight, sent as usize, "every word is accounted for");
    // reading frees the buffer and the stream resumes, in order
    let first = array.tiles[idx].pop_stream_input_beat(0).unwrap().0;
    assert_eq!(first, 0xB000);
    for _ in 0..20 {
        array.step_data_movement(&mut host);
    }
    assert_eq!(array.tiles[idx].stream_input_len(0), crate::device::tile::CORE_STREAM_INPUT_DEPTH);
}

/// The stall detectors' DMA progress signal counts MM2S bytes only. Every
/// functional byte an S2MM channel writes was first read by an MM2S channel or
/// put on the stream by a core (which retires instructions), so an S2MM fed by
/// neither is draining a bounded FIFO or writing trace-unit packets. Trace keeps
/// flowing while a design deadlocks (a stalled core still emits stall events),
/// so counting S2MM bytes kept deadlocked traced designs "progressing" forever.
#[test]
fn mm2s_byte_total_ignores_bytes_an_s2mm_writes() {
    use crate::device::dma::BdConfig;
    use crate::device::host_memory::HostMemory;

    let mut array = TileArray::npu1();
    let mut host = HostMemory::new();
    array.clock_mut().write_register(2, 0, 0x000F_FF20, 0x1); // ungate col 2
    let idx = array.tile_index(2, 2);
    {
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x400, 64)).unwrap();
        dma.start_channel(0, 0).unwrap();
    }
    for i in 0..16u32 {
        array.dma_engines[idx].push_stream_in(crate::device::dma::StreamData {
            data: 0x7ACE_0000 | i,
            tlast: false,
            channel: 0,
        });
    }
    for _ in 0..200 {
        array.step_data_movement(&mut host);
    }

    assert!(array.total_dma_bytes_transferred() > 0, "fixture: the S2MM must have written");
    assert_eq!(array.total_mm2s_bytes_transferred(), 0);
}

/// A control-packet read in the Lock_Request space performs the request and
/// returns its result (silicon, lock request probe 2026-11-08): an acquire_ge
/// 1 on a memtile lock holding 40 answers 1 and leaves 39.
#[test]
fn test_ctrl_packet_read_performs_lock_request() {
    let mut array = TileArray::npu1();
    let (col, row) = (1u8, 1u8);
    array.tile_mut(col, row).locks[5].set(40);

    // Lock_Request: base + id * 0x400 + acquire (0x200) + (change & 0x7F) << 2.
    let acquire_minus_one = 0xD0000 + 5 * 0x400 + 0x200 + ((-1i8 as u8 as u32 & 0x7F) << 2);
    assert!(array.handle_read_registers(col, row, acquire_minus_one, 1, 3));

    let response: Vec<u32> = array.tile(col, row).pending_ctrl_response.iter().map(|&(w, _)| w).collect();
    assert_eq!(response.len(), 2, "header + one result word");
    assert_eq!(response[1], 1, "request granted");
    assert_eq!(array.tile(col, row).locks[5].value, 39);
}

/// A control-packet read of a DMA channel status register returns the live channel state, as
/// a register-bus read does (silicon, lock-leftovers: the host read the memtile and shim
/// channel status over control packets and saw Running, Stalled_Lock_Acq and Cur_BD).
#[test]
fn test_ctrl_packet_read_of_a_dma_status_register_returns_the_channel_status() {
    use crate::device::regdb::device_reg_layout;
    let layout = device_reg_layout();
    for (row, status_offset, channel) in [
        (0u8, layout.shim_status_base + 4 * 2, 2u8),
        (1u8, layout.memtile_status_mm2s_base, 6u8),
        (2u8, layout.memory_status_mm2s_base, 2u8),
    ] {
        let mut array = TileArray::npu1();
        let col = 1u8;
        // A task on an unconfigured BD: Error_BD_Invalid is set in the channel status.
        array.dma_engine_mut(col, row).unwrap().enqueue_task(channel, 3, 0, false);
        let live = array.dma_engine(col, row).unwrap().get_channel_status(channel);
        assert_ne!(live, 0, "row {row}: the channel has a visible status");
        assert!(array.handle_read_registers(col, row, status_offset, 1, 0));
        let (data, _) = ctrl_response_words(&mut array, col, row)[1];
        assert_eq!(data, live, "row {row}");
    }
}

// === Path capacity: where a stalled stream stops (silicon, NPU1, 2026-11-11) ===
//
// The MM2S hand-off word belongs to the MM2S: the channel is Running while it holds one and
// reads Stalled_Stream_Backpressure while the switch's slave port refuses it. Measured by the
// onset probes (`tools/gen_path_onset_probe.py`, data `build/experiments/path-capacity/onset-len`
// and `onset-ports`) and the R4-D3 data race.

mod path_capacity {
    use super::*;
    use crate::device::dma::BdConfig;
    use xdna_archspec::aie2::stream_switch::compute;

    /// A compute tile whose MM2S ch0 streams `words` words through the tile's own switch into its
    /// S2MM ch0. `held` parks that S2MM on a lock nobody releases; otherwise it has no task.
    fn own_loop(words: u32, held: bool) -> (TileArray, usize, HostMemory) {
        let mut array = TileArray::npu1();
        array.clock_mut().ungate_all();
        let idx = array.tile_index(1, 2);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(compute::DMA_SLAVE_START as usize, compute::DMA_MASTER_START as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(1, BdConfig::simple_1d(0x400, words * 4)).unwrap();
        if held {
            dma.configure_bd(0, BdConfig::simple_1d(0x4000, 4096).with_acquire(5, 1))
                .unwrap();
            dma.start_channel(0, 0).unwrap();
        }
        dma.start_channel(2, 1).unwrap(); // combined channel 2 = MM2S ch0
        (array, idx, HostMemory::new())
    }

    /// The MM2S ch0 status after the route has settled: (Channel_Running, Stalled_Stream_Backpressure).
    fn mm2s_settled(words: u32, held: bool) -> (bool, bool) {
        let (mut array, idx, mut host) = own_loop(words, held);
        for _ in 0..600 {
            array.step_data_movement(&mut host);
        }
        let layout = &crate::device::regdb::device_reg_layout().memory_status;
        let status = array.dma_engines[idx].get_channel_status(2);
        (layout.channel_running.extract_bool(status), layout.stalled_stream_backpressure.extract_bool(status))
    }

    fn first_stalled(held: bool) -> u32 {
        (1..=40).find(|&n| mm2s_settled(n, held).1).expect("some length must stall")
    }

    /// MM2S into its own held S2MM: 22 words fit past the stall point and the channel finishes
    /// clean; the 23rd stays in the hand-off word, which reads as a sustained backpressure (the
    /// staging is empty by then). Silicon first stalls at N=23 (onset-len); the emulator used to
    /// first stall at 26 because the hand-off word sat outside the MM2S.
    #[test]
    fn mm2s_into_a_held_s2mm_stalls_at_23_words_and_is_clean_at_22() {
        assert_eq!(mm2s_settled(22, true), (false, false), "22 words finish clean");
        assert_eq!(
            mm2s_settled(23, true),
            (true, true),
            "the 23rd word waits in the hand-off: Running + backpressure"
        );
        assert_eq!(first_stalled(true), 23);
    }

    /// An S2MM with no task takes 6 words past the MM2S's stall point (slave 4 + local master 2,
    /// AM020 ch.2): 7 stalls. Silicon absorb threshold 6 (memloop/coreloop-fine idle); the
    /// emulator absorbed 7 because it counted the hand-off word as part of the path.
    #[test]
    fn mm2s_into_an_idle_s2mm_stalls_at_7_words() {
        assert_eq!(mm2s_settled(6, false), (false, false));
        assert_eq!(first_stalled(false), 7);
    }

    /// The DMA:0 master passes 16 words into a held S2MM (PORT_RUNNING count, onset-ports): the
    /// 15-deep ingress FIFO plus a 1-word skid. The stream switch's slave side holds 6 more.
    #[test]
    fn the_dma_master_passes_16_words_into_a_held_s2mm() {
        let (mut array, idx, mut host) = own_loop(40, true);
        for _ in 0..600 {
            array.step_data_movement(&mut host);
        }
        assert_eq!(array.dma_engines[idx].stream_in_len(), 16, "parked tile intake");
        assert_eq!(array.dma_engines[idx].input_fifo_capacity(), 16);
    }

    /// Does an MM2S BD of `words` words, streamed through its tile's own switch into a held S2MM
    /// on the same tile (phase 0, the silicon probes' `prod_own_nN` / `mem_own_nN`), reach its
    /// FINISHED_BD (lock release) with the S2MM never released? `memtile` picks tile (1,1)
    /// and the memtile addressing (Own window, own lock ids 64..); otherwise compute tile (1,2).
    fn finishes_into_held_s2mm(words: u32, memtile: bool) -> bool {
        use xdna_archspec::aie2::stream_switch::mem_tile;
        let mut array = TileArray::npu1();
        array.clock_mut().ungate_all();
        let (row, slave, master, mm2s, own_win, lock_base) = if memtile {
            (1, mem_tile::DMA_SLAVE_START, mem_tile::DMA_MASTER_START, 6u8, 0x80000u64, 64u8)
        } else {
            (2, compute::DMA_SLAVE_START, compute::DMA_MASTER_START, 2u8, 0, 0)
        };
        let idx = array.tile_index(1, row);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(slave as usize, master as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(1, BdConfig::simple_1d(own_win + 0x400, words * 4).with_release(lock_base + 6, 1))
            .unwrap();
        dma.configure_bd(0, BdConfig::simple_1d(own_win + 0x4000, 4096).with_acquire(lock_base + 5, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.start_channel(mm2s, 1).unwrap();
        let mut host = HostMemory::new();
        for _ in 0..600 {
            array.step_data_movement(&mut host);
        }
        array.tiles[idx].locks[6].value >= 1
    }

    /// The longest MM2S BD that finishes into a held S2MM on its own tile (phase 0) is 48 words
    /// on a compute tile and 52 on a memtile; 49 and 50 (compute), 53..55 (memtile) never
    /// finish until the S2MM is released (silicon, `gen_path_onset_probe.py` prod_own_nN /
    /// mem_own_nN, `build/experiments/path-capacity/onset-long`, two runs identical). A fetch
    /// reserves a whole granule of staging, a BD's short tail included: the emulator used to
    /// finish 50 / 54, admitting the tail into space a granule would not fit.
    #[test]
    fn the_longest_bd_that_finishes_into_a_held_s2mm_is_48_words_compute_52_memtile() {
        assert!(finishes_into_held_s2mm(48, false));
        assert!(!finishes_into_held_s2mm(49, false));
        assert!(!finishes_into_held_s2mm(50, false));
        assert!(finishes_into_held_s2mm(52, true));
        assert!(!finishes_into_held_s2mm(53, true));
        assert!(!finishes_into_held_s2mm(54, true));
    }

    /// Engine step (array cycles) at which an MM2S BD of `words` words on a tile's own
    /// loop into a held S2MM reaches FINISHED_BD (lock 6 released), and when it first
    /// offers a word to the switch (the S2MM channel's first stream word).
    fn finished_and_first_offer(words: u32, memtile: bool) -> (usize, usize) {
        use xdna_archspec::aie2::stream_switch::mem_tile;
        let mut array = TileArray::npu1();
        array.clock_mut().ungate_all();
        let (row, slave, master, mm2s, own_win, lock_base) = if memtile {
            (1, mem_tile::DMA_SLAVE_START, mem_tile::DMA_MASTER_START, 6u8, 0x80000u64, 64u8)
        } else {
            (2, compute::DMA_SLAVE_START, compute::DMA_MASTER_START, 2u8, 0, 0)
        };
        let idx = array.tile_index(1, row);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(slave as usize, master as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(1, BdConfig::simple_1d(own_win + 0x400, words * 4).with_release(lock_base + 6, 1))
            .unwrap();
        dma.configure_bd(0, BdConfig::simple_1d(own_win + 0x4000, 4096).with_acquire(lock_base + 5, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.start_channel(mm2s, 1).unwrap();
        let mut host = HostMemory::new();
        let (mut finished, mut first) = (None, None);
        for step in 0..600 {
            array.step_data_movement(&mut host);
            if first.is_none() && array.dma_engines[idx].stream_in_len() > 0 {
                first = Some(step);
            }
            if finished.is_none()
                && array.dma_engines[idx].channel_stats(mm2s).unwrap().transfers_completed >= 1
            {
                finished = Some(step);
            }
        }
        (finished.expect("BD finished"), first.expect("a word reached the S2MM"))
    }

    /// Silicon: FINISHED_BD = N + 8 (one word read per cycle), and the first word reaches the
    /// switch at 11 + min(N, 4) (the first granule is visible once its last word, or the BD's, has
    /// been read, plus `mm2s_read_to_offer_cycles`), compute and memtile alike (onset-len,
    /// onset-long). FINISHED is asserted absolutely; the offer is measured at the S2MM's intake,
    /// a fixed distance past the switch, so only its N-dependence is asserted.
    #[test]
    fn the_own_loop_finishes_one_cycle_per_word_and_offers_after_the_first_granule() {
        for memtile in [false, true] {
            let (f1, o1) = finished_and_first_offer(1, memtile);
            assert_eq!(f1, 9, "FINISHED_BD at N=1 (memtile={memtile})");
            for n in [2u32, 4, 8, 23, 46] {
                let (f, o) = finished_and_first_offer(n, memtile);
                assert_eq!(f, n as usize + 8, "FINISHED_BD at N={n} (memtile={memtile})");
                assert_eq!(o, o1 + n.min(4) as usize - 1, "first offer at N={n} (memtile={memtile})");
            }
        }
    }

    /// A core writing into a held DMA on its own tile: 25 words leave the core's `ms` write
    /// (3 in its output buffer + 22 through the Core:0 slave port); with the word still in `r0`
    /// that is the 26 of the R4-D3 core row (silicon 26/34/42/50 for 0..3 hops).
    #[test]
    fn a_core_into_a_held_own_tile_dma_writes_25_words_then_stalls_with_a_3_word_output_buffer() {
        let mut array = TileArray::npu1();
        array.clock_mut().ungate_all();
        let mut host = HostMemory::new();
        let idx = array.tile_index(1, 2);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(0, compute::DMA_MASTER_START as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x4000, 4096).with_acquire(5, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        let mut written = 0u32;
        for _ in 0..600 {
            // the core's blocking `ms` write: only when its output buffer has room
            if array.tiles[idx].stream_output_len(0) < crate::interpreter::execute::stream::STREAM_FIFO_DEPTH
            {
                array.tiles[idx].push_stream_output_beat(0, 0xC000 + written, false);
                written += 1;
            }
            array.step_data_movement(&mut host);
        }
        assert_eq!(crate::interpreter::execute::stream::STREAM_FIFO_DEPTH, 3);
        assert_eq!(array.tiles[idx].stream_output_len(0), 3);
        assert_eq!(written, 25);
    }

    /// Core to core one tile east, consumer not reading: 18 words in all (silicon,
    /// gen_stream_absorb_probe `direct`): output buffer 3, Core slave 4, one external hop 8,
    /// Core master 2, and a 1-word input buffer.
    #[test]
    fn core_to_core_one_hop_holds_18_words() {
        let mut array = TileArray::npu1();
        array.clock_mut().ungate_all();
        let mut host = HostMemory::new();
        let src = array.tile_index(1, 2);
        let dst = array.tile_index(2, 2);
        array.tiles[src]
            .stream_switch
            .configure_local_route(0, compute::EAST_MASTER_START as usize);
        array.tiles[dst]
            .stream_switch
            .configure_local_route(compute::WEST_SLAVE_START as usize, 0);
        let mut written = 0u32;
        for _ in 0..600 {
            if array.tiles[src].stream_output_len(0) < crate::interpreter::execute::stream::STREAM_FIFO_DEPTH
            {
                array.tiles[src].push_stream_output_beat(0, 0xD000 + written, false);
                written += 1;
            }
            array.step_data_movement(&mut host);
        }
        assert_eq!(written, 18);
        assert_eq!(array.tiles[dst].stream_input_len(0), 1);
    }
}

// -- Which stream switches charge a word the adaptive-gate wake cycle -------------------------
//
// Silicon (no-data trace probe, one capture per route; arrivals of trace packets 135..400 idle
// cycles apart against packets 48 apart, at the next shim's S2MM): core (c,2) -> memtile ->
// shim S2MM +2; core (c,2) -> memtile -> shim (c,0) -> shim (c+1,0) S2MM +2; memtile (c,1) own
// trace -> shim S2MM +1; shim (c,0) own trace -> shim (c+1,0) S2MM +0; and the shim's own
// packets into its own S2MM arrive at the same delay after thousands of quiet cycles as after
// none (three bridge captures). Only one assignment fits all of them: a gated compute or memtile
// switch costs a word one cycle, the source's own switch included, and a shim switch costs
// nothing. A word through an awake switch is the reference.

mod gate_wake {
    use super::*;
    use crate::device::host_memory::HostMemory;
    use crate::device::stream_switch::{PacketHeader, PacketType};
    use xdna_archspec::aie2::stream_switch::{compute, mem_tile, shim};

    const COL: u8 = 1;
    const AWAKE: u8 = 12; // 2^12 idle cycles: never engages within a test
    const GATED: u8 = 3; // 2^3: engaged after the 16 idle warm-up steps

    /// A route: the slave the word is pushed into, then (col, row, slave, master) per switch;
    /// the word is seen arriving when the last master holds it.
    struct Route {
        start: (u8, u8, usize),
        hops: Vec<(u8, u8, usize, usize)>,
    }

    fn core_to_shim() -> Route {
        Route {
            start: (COL, 2, compute::TRACE_SLAVE_START as usize),
            hops: vec![
                (COL, 2, compute::TRACE_SLAVE_START as usize, compute::SOUTH_MASTER_START as usize),
                (COL, 1, mem_tile::NORTH_SLAVE_START as usize, mem_tile::SOUTH_MASTER_START as usize),
                (COL, 0, shim::NORTH_SLAVE_START as usize, shim::SOUTH_MASTER_START as usize),
            ],
        }
    }

    fn core_to_next_shim() -> Route {
        Route {
            start: (COL, 2, compute::TRACE_SLAVE_START as usize),
            hops: vec![
                (COL, 2, compute::TRACE_SLAVE_START as usize, compute::SOUTH_MASTER_START as usize),
                (COL, 1, mem_tile::NORTH_SLAVE_START as usize, mem_tile::SOUTH_MASTER_START as usize),
                (COL, 0, shim::NORTH_SLAVE_START as usize, shim::EAST_MASTER_START as usize),
                (COL + 1, 0, shim::WEST_SLAVE_START as usize, shim::SOUTH_MASTER_START as usize),
            ],
        }
    }

    fn memtile_to_shim() -> Route {
        Route {
            start: (COL, 1, mem_tile::TRACE_SLAVE_START as usize),
            hops: vec![
                (COL, 1, mem_tile::TRACE_SLAVE_START as usize, mem_tile::SOUTH_MASTER_START as usize),
                (COL, 0, shim::NORTH_SLAVE_START as usize, shim::SOUTH_MASTER_START as usize),
            ],
        }
    }

    fn shim_to_next_shim() -> Route {
        Route {
            start: (COL, 0, shim::TRACE_SLAVE_START as usize),
            hops: vec![
                (COL, 0, shim::TRACE_SLAVE_START as usize, shim::EAST_MASTER_START as usize),
                (COL + 1, 0, shim::WEST_SLAVE_START as usize, shim::SOUTH_MASTER_START as usize),
            ],
        }
    }

    fn shim_own() -> Route {
        Route {
            start: (COL, 0, shim::TRACE_SLAVE_START as usize),
            hops: vec![(COL, 0, shim::TRACE_SLAVE_START as usize, shim::SOUTH_MASTER_START as usize)],
        }
    }

    /// The shim's own DMA MM2S 0 entry: the slave the shim mux's DMA:0 -> South 3 feeds.
    const SHIM_DMA_SLAVE: usize = shim::SOUTH_SLAVE_START as usize + 3;

    fn shim_dma_to_memtile() -> Route {
        Route {
            start: (COL, 0, SHIM_DMA_SLAVE),
            hops: vec![
                (COL, 0, SHIM_DMA_SLAVE, shim::NORTH_MASTER_START as usize),
                (COL, 1, mem_tile::SOUTH_SLAVE_START as usize, mem_tile::NORTH_MASTER_START as usize),
            ],
        }
    }

    /// Steps from the push until the packet's first word is in the route's last master, with the switches in
    /// `gated` idle long enough to have engaged their adaptive gate and every other switch awake.
    fn steps_to_arrive(route: &Route, gated: &[(u8, u8)]) -> u32 {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        for &(col, row, slave, master) in &route.hops {
            let period = if gated.contains(&(col, row)) { GATED } else { AWAKE };
            array.clock_mut().set_adaptive_abort_period(col, row, period);
            // Packet-switched, as the trace flows are: slot 0 of the slave takes id 1 to
            // arbiter 0 / msel 0, which the master accepts.
            let switch = &mut array.tile_mut(col, row).stream_switch;
            switch.slaves[slave].packet_enable = true;
            switch.configure_slave_slot(slave, 0, 1 << 24 | 0x1f << 16 | 1 << 8);
            switch.configure_master_packet(master, 1 << 31 | 1 << 30 | 1 << 3);
        }
        for _ in 0..16 {
            array.step_data_movement(&mut host);
        }
        for &(col, row, _, _) in &route.hops {
            assert_eq!(
                array.clock().is_adaptive_ss_engaged(col, row),
                gated.contains(&(col, row)),
                "idle counter of ({col},{row}) before the push"
            );
        }
        // The words enter at their source, through the source's own slave port: the trace unit of the
        // start tile, or the shim's DMA MM2S 0 through the mux.
        let (scol, srow, sport) = route.start;
        let sidx = array.tile_index(scol, srow);
        let header = PacketHeader::new(1, scol, srow).with_type(PacketType::Trace).encode();
        let words = [(header, false), (0xDEAD_BEEF, true)];
        if sport == SHIM_DMA_SLAVE && srow == 0 {
            // what the shim mux programming records for MM2S 0 (`Tile::shim_mux_mm2s_slaves`)
            array.tile_mut(scol, srow).shim_mux_mm2s_slaves[0] = Some(SHIM_DMA_SLAVE);
            let mm2s0 = array.dma_engines[sidx].s2mm_channel_count() as u8;
            let queue = words.iter().map(|&(data, tlast)| crate::device::dma::StreamData {
                data,
                tlast,
                channel: mm2s0,
            });
            array.dma_engines[sidx].prepend_stream_out_for_channel(mm2s0, queue.collect());
        } else if srow == 1 {
            array.tiles[sidx].mem_trace.queue_words(&words);
        } else {
            array.tiles[sidx].core_trace.queue_words(&words);
        }
        let &(lcol, lrow, _, lmaster) = route.hops.last().unwrap();
        let lidx = array.tile_index(lcol, lrow);
        for step in 1..=40 {
            array.step_data_movement(&mut host);
            // In the master, or through it to the next switch in the same cycle.
            let last = &array.tiles[lidx].stream_switch.masters[lmaster];
            if last.has_data() || last.cycle_beat {
                return step;
            }
        }
        panic!("the word never reached the last master");
    }

    /// Extra steps the route takes with `gated` engaged, against every switch awake.
    fn wake_cost(route: &Route, gated: &[(u8, u8)]) -> i64 {
        steps_to_arrive(route, gated) as i64 - steps_to_arrive(route, &[]) as i64
    }

    #[test]
    fn a_gated_core_switch_costs_its_own_trace_word_one_cycle() {
        assert_eq!(wake_cost(&core_to_shim(), &[(COL, 2)]), 1);
    }

    #[test]
    fn a_gated_memtile_costs_a_crossing_word_one_cycle() {
        assert_eq!(wake_cost(&core_to_shim(), &[(COL, 1)]), 1);
    }

    #[test]
    fn a_gated_shim_switch_costs_a_crossing_word_nothing() {
        assert_eq!(wake_cost(&core_to_shim(), &[(COL, 0)]), 0);
        assert_eq!(wake_cost(&core_to_next_shim(), &[(COL, 0)]), 0);
        assert_eq!(wake_cost(&core_to_next_shim(), &[(COL + 1, 0)]), 0);
    }

    /// Silicon: core trace to its own column's shim S2MM +2, to the next column's +2.
    #[test]
    fn the_core_trace_routes_pay_two_cycles_when_every_switch_is_gated() {
        assert_eq!(wake_cost(&core_to_shim(), &[(COL, 2), (COL, 1), (COL, 0)]), 2);
        assert_eq!(wake_cost(&core_to_next_shim(), &[(COL, 2), (COL, 1), (COL, 0), (COL + 1, 0)]), 2);
    }

    /// Silicon: a memtile's own trace packets into the shim S2MM +1.
    #[test]
    fn a_memtile_trace_word_pays_one_cycle_for_its_own_gated_switch() {
        assert_eq!(wake_cost(&memtile_to_shim(), &[(COL, 1), (COL, 0)]), 1);
    }

    /// Silicon: a shim's own trace packets +0, into its own S2MM or the next shim's.
    #[test]
    fn a_shim_trace_word_pays_nothing() {
        assert_eq!(wake_cost(&shim_own(), &[(COL, 0)]), 0);
        assert_eq!(wake_cost(&shim_to_next_shim(), &[(COL, 0), (COL + 1, 0)]), 0);
    }

    /// Unmeasured, kept from the earlier model: a data word of the shim's own DMA MM2S into a
    /// quiet shim switch is held one cycle (the measured exemptions are trace words and words
    /// from North and West).
    #[test]
    fn a_shim_dma_word_into_a_quiet_shim_switch_is_held_one_cycle() {
        assert_eq!(wake_cost(&shim_dma_to_memtile(), &[(COL, 0)]), 1);
        assert_eq!(wake_cost(&shim_dma_to_memtile(), &[(COL, 0), (COL, 1)]), 2);
    }
}

// -- A quiet switch on a stream's route holds its first word, and the hold reaches the source ----------------
//
// Silicon (NPU1, 2026-11-13, crossing-wake probes v1 / v2 / v3, slack, depth probes 9 / 10 / 11, sw): every
// compute or memtile switch on a stream's route, the source's included, that no word has crossed for its abort
// period holds the stream's first word one cycle. The source switch's hold is the MM2S port's own: the port
// cannot send the first word in the cycle it offers it. The hold of the switch k hops out reaches the port as a
// one-cycle stall at the stream's slot 8k (the port's cycle first word + 8k, later by every cycle the port has
// stalled since); a stall whose slot finds the port with nothing to send (the stream's idle cycle) costs nothing.
// The model holds the word at the switch's port boundary only (`quiet_hold`); the slot 8k is the register slices'
// back-pressure, a stage a cycle over 4k stages of 2 words. A word parked in a quiet switch is not activity, and
// the parked word's restart is held the same way (sw: the own-tile S2MM restart).

mod crossing_hold {
    use super::*;
    use crate::device::dma::BdConfig;
    use crate::device::host_memory::HostMemory;
    use xdna_archspec::aie2::stream_switch::compute;

    const COL: u8 = 1;
    const AWAKE: u8 = 12; // 2^12 idle cycles: never engages within a test
    const GATED: u8 = 3; // 2^3: engaged after the warm-up
    const GO: usize = 5; // the source MM2S waits on this lock of (COL, 2), as the probes' head does

    /// A stream from (COL, 2)'s MM2S 0 straight north into the S2MM 0 of (COL, `receiver`), BDs of `bds` words
    /// chained, held on the GO lock through a warm-up long enough to engage the switches of the rows in `quiet`.
    /// Returns the steps, counted from the GO release, at which a word entered the source switch's DMA 0 slave
    /// (the MM2S port's beats).
    fn north_stream(bds: &[u32], receiver: u8, quiet: &[u8]) -> Vec<u32> {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        for row in 2..=receiver {
            array.clock_mut().set_adaptive_abort_period(
                COL,
                row,
                if quiet.contains(&row) { GATED } else { AWAKE },
            );
            let switch = &mut array.tile_mut(COL, row).stream_switch;
            let from = if row == 2 {
                compute::DMA_SLAVE_START
            } else {
                compute::SOUTH_SLAVE_START
            };
            let to = if row == receiver {
                compute::DMA_MASTER_START
            } else {
                compute::NORTH_MASTER_START
            };
            switch.configure_local_route(from as usize, to as usize);
        }
        let rx = array.tile_index(COL, receiver);
        array.dma_engines[rx]
            .configure_bd(0, BdConfig::simple_1d(0x4000, 4096))
            .unwrap();
        array.dma_engines[rx].start_channel(0, 0).unwrap();
        let src = array.tile_index(COL, 2);
        for (i, &words) in bds.iter().enumerate() {
            let mut bd = BdConfig::simple_1d(0x400 + 0x200 * i as u64, words * 4);
            if i == 0 {
                bd = bd.with_acquire(GO as u8, 1);
            }
            if i + 1 < bds.len() {
                bd = bd.with_next(2 + i as u8);
            }
            array.dma_engines[src].configure_bd(1 + i as u8, bd).unwrap();
        }
        array.dma_engines[src].start_channel(2, 1).unwrap(); // combined channel 2 = MM2S 0
        for _ in 0..40 {
            array.step_data_movement(&mut host);
        }
        for row in 2..=receiver {
            assert_eq!(
                array.clock().is_adaptive_ss_engaged(COL, row),
                quiet.contains(&row),
                "({COL},{row}) at GO"
            );
        }
        array.tiles[src].locks[GO].value = 1;
        let total: u32 = bds.iter().sum();
        let mut beats = Vec::new();
        for step in 0..400 {
            array.step_data_movement(&mut host);
            if array.tiles[src].stream_switch.slaves[compute::DMA_SLAVE_START as usize].cycle_beat {
                beats.push(step);
            }
            if beats.len() == total as usize {
                return beats;
            }
        }
        panic!("the stream did not leave the port: {} of {total} words", beats.len());
    }

    /// The port's cycles without a beat between its first and its last, relative to the first.
    fn port_stalls(beats: &[u32]) -> Vec<u32> {
        let first = beats[0];
        (beats[0]..*beats.last().unwrap())
            .filter(|c| !beats.contains(c))
            .map(|c| c - first)
            .collect()
    }

    #[test]
    fn a_full_rate_head_leaves_the_port_on_consecutive_cycles_when_every_switch_is_awake() {
        let beats = north_stream(&[24], 3, &[]);
        assert_eq!(port_stalls(&beats), Vec::<u32>::new());
    }

    /// k = 0: the source switch's hold is the port's: the first word leaves one cycle late, the rest behind it.
    #[test]
    fn a_quiet_source_switch_holds_the_first_word_at_the_mm2s_port() {
        let awake = north_stream(&[24], 3, &[]);
        let quiet = north_stream(&[24], 3, &[2]);
        assert_eq!(quiet, awake.iter().map(|b| b + 1).collect::<Vec<_>>());
    }

    /// k = 1 (slack, depth probes 9 / 10 / 11 outward rows: the port cannot send at first word + 8).
    #[test]
    fn the_hold_one_hop_out_stalls_the_port_at_first_word_plus_8() {
        let awake = north_stream(&[24], 3, &[]);
        let quiet = north_stream(&[24], 3, &[3]);
        assert_eq!(quiet[0], awake[0], "the source switch is awake");
        assert_eq!(port_stalls(&quiet), vec![8]);
        let both = north_stream(&[24], 3, &[2, 3]);
        assert_eq!(both[0], awake[0] + 1);
        assert_eq!(port_stalls(&both), vec![8]);
    }

    /// k = 2 and 3 with every switch quiet (slack's quiet twins): slots 16 and 24, each one cycle later for the
    /// stall before it.
    #[test]
    fn the_holds_two_and_three_hops_out_stall_the_port_at_slots_16_and_24() {
        assert_eq!(port_stalls(&north_stream(&[40], 4, &[2, 3, 4])), vec![8, 17]);
        assert_eq!(port_stalls(&north_stream(&[40], 5, &[2, 3, 4, 5])), vec![8, 17, 26]);
    }

    /// slack h24n3w3q (silicon: two stalls, not three): with the slots shifted by the stalls at 8 and 16, the third
    /// hold's slot 24 is the 24-word head's idle cycle.
    #[test]
    fn the_third_hold_is_absorbed_by_a_24_word_head_after_two_stalls() {
        assert_eq!(port_stalls(&north_stream(&[24, 8], 5, &[2, 3, 4, 5])), vec![8, 17, 26]);
        assert_eq!(north_stream(&[24, 8], 5, &[2, 3, 4, 5]), north_stream(&[24, 8], 4, &[2, 3, 4]));
    }

    /// Crossing-wake arm b and v3's split heads: the intermediate switch awake, the far ones quiet; the holds
    /// still land at + 16 and + 24.
    #[test]
    fn an_awake_switch_between_does_not_move_a_far_hold() {
        assert_eq!(port_stalls(&north_stream(&[40], 4, &[2, 4])), vec![16]);
        assert_eq!(port_stalls(&north_stream(&[40], 5, &[2, 4, 5])), vec![16, 25]);
    }

    /// A stall that lands on the stream's idle cycle (the BD boundary after a 16-word head) costs nothing.
    #[test]
    fn a_far_hold_landing_on_the_heads_idle_cycle_is_absorbed() {
        let source_only = north_stream(&[16, 8], 4, &[2]);
        let far_quiet = north_stream(&[16, 8], 4, &[2, 4]);
        assert_eq!(port_stalls(&source_only), vec![16], "the BD boundary's idle cycle");
        assert_eq!(far_quiet, source_only);
    }

    /// v3's h17n2w3 (silicon: the 7th and 8th finishes one later): the hold's slot 16 is the 17-word head's last word,
    /// and the BD boundary's idle cycle follows the word at the port, so the stall reaches the next BD.
    #[test]
    fn a_stall_on_a_heads_last_word_does_not_use_up_the_bd_boundarys_idle_cycle() {
        assert_eq!(port_stalls(&north_stream(&[17, 8], 4, &[2, 4])), vec![16, 18]);
    }

    /// `north_stream` with packet BDs (id 1, one header each) and the switches of the rows in `packet` routing
    /// the stream through packet rules (slot 0: id 1 to arbiter 0 / msel 0; the receiver's DMA master drops the
    /// header), every other switch through a circuit route.
    fn north_packet_stream(bds: &[u32], receiver: u8, quiet: &[u8], packet: &[u8]) -> Vec<u32> {
        north_packet_run(bds, receiver, quiet, packet).0
    }

    /// `north_packet_stream`'s port beats, and the steps at which the receiver's DMA master passed a word to its
    /// S2MM (the packet without its header).
    fn north_packet_run(bds: &[u32], receiver: u8, quiet: &[u8], packet: &[u8]) -> (Vec<u32>, Vec<u32>) {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        for row in 2..=receiver {
            array.clock_mut().set_adaptive_abort_period(
                COL,
                row,
                if quiet.contains(&row) { GATED } else { AWAKE },
            );
            let switch = &mut array.tile_mut(COL, row).stream_switch;
            let from = if row == 2 {
                compute::DMA_SLAVE_START
            } else {
                compute::SOUTH_SLAVE_START
            } as usize;
            let to = if row == receiver {
                compute::DMA_MASTER_START
            } else {
                compute::NORTH_MASTER_START
            } as usize;
            if packet.contains(&row) {
                switch.slaves[from].packet_enable = true;
                switch.configure_slave_slot(from, 0, 1 << 24 | 0x1f << 16 | 1 << 8);
                let drop = if row == receiver { 1 << 7 } else { 0 };
                switch.configure_master_packet(to, 1 << 31 | 1 << 30 | drop | 1 << 3);
            } else {
                switch.configure_local_route(from, to);
            }
        }
        let rx = array.tile_index(COL, receiver);
        array.dma_engines[rx]
            .configure_bd(0, BdConfig::simple_1d(0x4000, 4096))
            .unwrap();
        array.dma_engines[rx].start_channel(0, 0).unwrap();
        let src = array.tile_index(COL, 2);
        for (i, &words) in bds.iter().enumerate() {
            let mut bd = BdConfig::simple_1d(0x400 + 0x200 * i as u64, words * 4);
            if i == 0 {
                bd = bd.with_acquire(GO as u8, 1);
            }
            if i + 1 < bds.len() {
                bd = bd.with_next(2 + i as u8);
            }
            bd.enable_packet = true;
            bd.packet_id = 1;
            array.dma_engines[src].configure_bd(1 + i as u8, bd).unwrap();
        }
        array.dma_engines[src].start_channel(2, 1).unwrap();
        for _ in 0..40 {
            array.step_data_movement(&mut host);
        }
        for row in 2..=receiver {
            assert_eq!(
                array.clock().is_adaptive_ss_engaged(COL, row),
                quiet.contains(&row),
                "({COL},{row}) at GO"
            );
        }
        array.tiles[src].locks[GO].value = 1;
        let total: u32 = bds.iter().map(|w| w + 1).sum();
        let payload: u32 = bds.iter().sum();
        let (mut beats, mut arrivals) = (Vec::new(), Vec::new());
        for step in 0..400 {
            array.step_data_movement(&mut host);
            if array.tiles[src].stream_switch.slaves[compute::DMA_SLAVE_START as usize].cycle_beat {
                beats.push(step);
            }
            if array.tiles[rx].stream_switch.masters[compute::DMA_MASTER_START as usize].cycle_beat {
                arrivals.push(step);
            }
            if beats.len() == total as usize && arrivals.len() == payload as usize {
                return (beats, arrivals);
            }
        }
        panic!(
            "the stream did not arrive: {} of {total} words sent, {} of {payload} received",
            beats.len(),
            arrivals.len()
        );
    }

    /// The stream's slots (port cycles from the first word, less the stalls before) at which the port stalled.
    fn stall_slots(beats: &[u32]) -> Vec<u32> {
        port_stalls(beats).iter().enumerate().map(|(i, c)| c - i as u32).collect()
    }

    /// (S) on a packet-routed hop: a quiet switch one hop out holds the packet stream's first word as it holds a
    /// circuit stream's, and the hold reaches the port at slot 8 (silicon: packet_flow / fanin / fanout p4 into a
    /// quiet (0,2), the compute probe's stream A into a quiet (0,3)).
    #[test]
    fn a_quiet_packet_switched_hop_holds_the_port_at_slot_8() {
        for source_packet in [false, true] {
            let pkt: &[u8] = if source_packet { &[2, 3] } else { &[3] };
            let awake = stall_slots(&north_packet_stream(&[16], 3, &[], pkt));
            let quiet = stall_slots(&north_packet_stream(&[16], 3, &[3], pkt));
            let mut want = awake.clone();
            want.push(8);
            want.sort();
            assert_eq!(quiet, want, "source switch packet-routed = {source_packet}");
        }
    }

    /// (P) every switch that routes the stream through packet rules holds every packet one cycle at its packet
    /// stage, slot 8k + 4 for the switch k hops out, whatever its quiet state. Silicon: fanout p4 / p5 (circuit at
    /// the source, packet one hop out) 12; packet_flow p5 (packet at both) 4 12; fanout p6 (circuit, packet,
    /// packet) 12 20 with the far switch awake.
    #[test]
    fn every_packet_switched_hop_holds_the_port_at_slot_8k_plus_4() {
        assert_eq!(stall_slots(&north_packet_stream(&[16], 3, &[], &[3])), vec![12]);
        assert_eq!(stall_slots(&north_packet_stream(&[16], 3, &[], &[2, 3])), vec![4, 12]);
        assert_eq!(stall_slots(&north_packet_stream(&[24], 4, &[], &[3, 4])), vec![12, 20]);
        assert_eq!(stall_slots(&north_packet_stream(&[24], 4, &[], &[2, 3, 4])), vec![4, 12, 20]);
    }

    /// (S) and (P) together: compute probe stream A (packet at the source and one hop out, the far switch quiet:
    /// 4 8 12) and fanout p6 (circuit, packet, packet, the switch two hops out quiet: 12 16 20).
    #[test]
    fn the_quiet_hold_and_the_packet_stage_holds_interleave_by_slot() {
        assert_eq!(stall_slots(&north_packet_stream(&[16], 3, &[3], &[2, 3])), vec![4, 8, 12]);
        assert_eq!(stall_slots(&north_packet_stream(&[24], 4, &[4], &[3, 4])), vec![12, 16, 20]);
    }

    /// (P) and (S) hold the stream inside the switches: the source port's stalls are the back-pressure of a
    /// head held downstream, and the receiver takes the packet's words on consecutive cycles. Silicon: the memtile's S2MM ports take the packet streams of the compute tile above
    /// (packet at the source and at the memtile) and the shim's fills (packet at the shim and at the memtile)
    /// without a gap, while the sources stall at 4 and 12.
    #[test]
    fn the_receiver_takes_a_held_packet_without_a_gap() {
        for (receiver, quiet, packet) in [
            (3, &[][..], &[2u8, 3][..]),
            (3, &[3u8][..], &[2, 3][..]),
            (3, &[][..], &[3][..]),
            (4, &[][..], &[3, 4][..]),
            (4, &[3][..], &[2, 3, 4][..]),
            (4, &[2, 3, 4][..], &[2, 3, 4][..]),
        ] {
            let (beats, arrivals) = north_packet_run(&[40], receiver, quiet, packet);
            assert!(!port_stalls(&beats).is_empty(), "the source stalls ({quiet:?}, {packet:?})");
            assert_eq!(
                port_stalls(&arrivals),
                Vec::<u32>::new(),
                "receiver ({quiet:?}, {packet:?}): {arrivals:?}"
            );
        }
    }

    /// The drain hold (`parked_drain`) leaves (P) and (S) as they are, packet hops included: with quiet packet-routed
    /// and circuit switches on the stream, the source port keeps the packet stage's and the quiet hops' stalls, no
    /// drain hold is queued, and a receiver on a circuit route under a quiet packet hop takes the stream without a
    /// gap, as the packet receivers above do. (A flowing stream's first word launches no drain hold anyway: no word
    /// has crossed the hop below yet, so the walk down has no route to follow; the receiver's circuit route passes
    /// the header on as a word.)
    #[test]
    fn a_circuit_receiver_below_a_quiet_packet_hop_gets_no_drain_hold() {
        for (receiver, quiet, packet, slots) in [
            (4, &[3u8][..], &[3u8][..], vec![8, 12]),
            (4, &[2, 3][..], &[2, 3][..], vec![4, 8, 12]),
            (5, &[3, 4][..], &[3][..], vec![8, 12, 16]),
        ] {
            let (beats, arrivals) = north_packet_run(&[40], receiver, quiet, packet);
            assert_eq!(stall_slots(&beats), slots, "source ({quiet:?}, {packet:?})");
            assert_eq!(
                port_stalls(&arrivals),
                Vec::<u32>::new(),
                "receiver ({quiet:?}, {packet:?}): {arrivals:?}"
            );
        }
    }

    /// (P) acts on every packet, not on a stream's first: the second packet of a chain (compute probe same04:
    /// 16 words, the BD boundary's idle cycle, then 4 words) stalls at its own slot 4; its slot 12 is after its
    /// last word and costs nothing.
    #[test]
    fn the_packet_stage_holds_each_packet_from_its_own_header() {
        // Port cycles: A (header + 16) stalls at slots 4 and 12 (cycles 4, 13) and ends at cycle 18; the BD
        // boundary's idle cycle 19 (slot 17); B's header at slot 18 (cycle 20), its slot 4 = slot 22 at cycle 24.
        assert_eq!(port_stalls(&north_packet_stream(&[16, 4], 3, &[], &[2, 3])), vec![4, 13, 19, 24]);
    }

    /// A compute tile whose MM2S 0 fills its own switch toward its S2MM 0, parked on a lock; the S2MM is released
    /// after a long park. Returns the step after the release at which the switch's DMA 0 master first passes a
    /// word to the S2MM.
    fn own_restart(quiet: bool) -> u32 {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        array
            .clock_mut()
            .set_adaptive_abort_period(COL, 2, if quiet { GATED } else { AWAKE });
        let idx = array.tile_index(COL, 2);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(compute::DMA_SLAVE_START as usize, compute::DMA_MASTER_START as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x4000, 256).with_acquire(GO as u8, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.configure_bd(1, BdConfig::simple_1d(0x400, 256)).unwrap();
        dma.start_channel(2, 1).unwrap();
        for _ in 0..200 {
            array.step_data_movement(&mut host);
        }
        assert_eq!(array.clock().is_adaptive_ss_engaged(COL, 2), quiet, "a parked feed is not activity");
        array.tiles[idx].locks[GO].value = 1;
        for step in 0..100 {
            array.step_data_movement(&mut host);
            if array.tiles[idx].stream_switch.masters[compute::DMA_MASTER_START as usize].cycle_beat {
                return step;
            }
        }
        panic!("the parked feed never restarted");
    }

    /// sw (18 silicon runs): the own-tile restart is one cycle later when the switch was quiet.
    #[test]
    fn a_quiet_switch_holds_a_parked_feeds_restart_one_cycle() {
        assert_eq!(own_restart(true), own_restart(false) + 1);
    }

    /// The own-tile restart of `own_restart`, on the trace clock: the MM2S 0's STREAM_BACKPRESSURE fall (its
    /// first low cycle after the park, the level held from before the release) counted from the S2MM 0's grant (the first cycle its STALLED_LOCK is low). Both are
    /// memory-module events, one timer, as in the probes.
    fn own_restart_backpressure_fall(quiet: bool) -> u64 {
        use crate::interpreter::state::EventType;
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        array
            .clock_mut()
            .set_adaptive_abort_period(COL, 2, if quiet { GATED } else { AWAKE });
        let idx = array.tile_index(COL, 2);
        array.tiles[idx]
            .stream_switch
            .configure_local_route(compute::DMA_SLAVE_START as usize, compute::DMA_MASTER_START as usize);
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x4000, 256).with_acquire(GO as u8, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.configure_bd(1, BdConfig::simple_1d(0x400, 256)).unwrap();
        dma.start_channel(2, 1).unwrap();
        let mut cycle = 1u64;
        for _ in 0..200 {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            cycle += 1;
        }
        let _ = array.dma_engines[idx].drain_trace_events();
        array.tiles[idx].locks[GO].value = 1;
        let mut grant = None;
        let mut level = std::collections::BTreeMap::new();
        for _ in 0..100 {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            for (at, e) in array.dma_engines[idx].drain_trace_events() {
                match e {
                    EventType::DmaStalledLock { channel: 0, active: false } => grant = grant.or(Some(at)),
                    EventType::DmaStreamStarvation { channel: 2, active } => {
                        level.insert(at, active);
                    }
                    _ => {}
                }
            }
            cycle += 1;
        }
        // As a trace unit records it: the last write of a cycle sets the level.
        let fall = level.iter().find(|&(_, &active)| !active).map(|(&at, _)| at);
        fall.expect("the backpressure fell") - grant.expect("the S2MM got its lock")
    }

    /// sw (18 silicon runs, one timer): the MM2S's backpressure falls at grant + 5 when the switch was awake and
    /// + 6 when it was quiet: in the cycle the slave port takes the held hand-off word, not the cycle after
    /// (the level is settled after the routing pass, `settle_egress_backpressure`).
    #[test]
    fn an_own_tile_restart_drops_the_mm2s_backpressure_at_grant_plus_5_or_6() {
        assert_eq!(own_restart_backpressure_fall(false), 5, "awake");
        assert_eq!(own_restart_backpressure_fall(true), 6, "quiet");
    }

    /// An MM2S 0 of `row` (2: compute, 1: memtile) streaming into its own tile's S2MM 0, parked on a lock, both
    /// on a switch left idle past the default abort period: the cycles from the MM2S's START_TASK to the rises of
    /// its STREAM_BACKPRESSURE as a trace unit records it (the last write of a cycle sets the level).
    fn own_onset_backpressure_rises(row: u8) -> Vec<u64> {
        use crate::interpreter::state::EventType;
        use xdna_archspec::aie2::stream_switch::mem_tile;
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        let idx = array.tile_index(COL, row);
        let (slave, master) = if row == 1 {
            (mem_tile::DMA_SLAVE_START, mem_tile::DMA_MASTER_START)
        } else {
            (compute::DMA_SLAVE_START, compute::DMA_MASTER_START)
        };
        array.tiles[idx]
            .stream_switch
            .configure_local_route(slave as usize, master as usize);
        let mm2s0 = array.dma_engines[idx].s2mm_channel_count() as u8;
        let dma = &mut array.dma_engines[idx];
        dma.configure_bd(0, BdConfig::simple_1d(0x4000, 4096).with_acquire(GO as u8, 1))
            .unwrap();
        dma.start_channel(0, 0).unwrap();
        dma.configure_bd(1, BdConfig::simple_1d(0x400, 160)).unwrap();
        let mut cycle = 1u64;
        for _ in 0..300 {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            cycle += 1;
        }
        let _ = array.dma_engines[idx].drain_trace_events();
        array.set_dma_cycle(cycle);
        array.dma_engines[idx].start_channel(mm2s0, 1).unwrap();
        let mut start = None;
        let mut level = std::collections::BTreeMap::new();
        for _ in 0..100 {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            for (at, e) in array.dma_engines[idx].drain_trace_events() {
                match e {
                    EventType::DmaStartTask { channel } if channel == mm2s0 => start = start.or(Some(at)),
                    EventType::DmaStreamStarvation { channel, active } if channel == mm2s0 => {
                        level.insert(at, active);
                    }
                    _ => {}
                }
            }
            cycle += 1;
        }
        let start = start.expect("the MM2S started");
        let mut high = false;
        let mut rises = Vec::new();
        for (&at, &active) in &level {
            if active && !high {
                rises.push(at - start);
            }
            high = active;
        }
        rises
    }

    /// onset-ports (prod_own / mem_own, n20 and n40, h1 = h2; one timer): the first word's refusal pulse at
    /// START_TASK + 15 on a compute tile and + 16 on a memtile, and for 40 words the held onset at + 38 / + 39.
    /// Both are the cycles the slave port refuses the hand-off word, one before a level read at the next step.
    #[test]
    fn an_own_tile_onset_raises_the_mm2s_backpressure_in_the_refused_cycle() {
        assert_eq!(own_onset_backpressure_rises(2), vec![15, 38], "compute");
        assert_eq!(own_onset_backpressure_rises(1), vec![16, 39], "memtile");
    }
}

// -- A source parked on a full path into a shim S2MM: the drain after the shim's start ---------------------
//
// Silicon (bridge corpus 2026-11, three captures each, both compilers): a source parked on a full path into a
// shim S2MM whose task starts 195..290 cycles after the source stopped. The shim switch's 8 words reach the
// S2MM at START_TASK + 6 .. + 13, and its STREAM_STARVATION pulses for one cycle at + 6 + 9k - 1 for every switch
// k = 1 .. S - 1 hops up the route from the shim's (S switches from source to shim, the shim's own included):
// + 14 for a memtile source (memtile_dmas dma_configure_task_runtime_len / _token, runtime_cumsum's later
// tasks), + 14 and + 23 for a compute source (core_dmas dma_configure_task_token, packet_flow_same_id_merge_3way,
// objectfifo_repeat init_values_repeat.chess). Each switch holding parked words saw no crossing for longer than
// its abort period, so it is quiet, and the first word to leave it after the drain starts is held one cycle;
// the shim's switch does not hold.
mod parked_drain {
    use super::*;
    use crate::device::dma::BdConfig;
    use crate::device::host_memory::HostMemory;
    use crate::interpreter::state::EventType;
    use xdna_archspec::aie2::stream_switch::{compute, mem_tile, shim};

    const COL: u8 = 1;
    const AWAKE: u8 = 12; // 2^12 idle cycles: never engages within a test
    const QUIET: u8 = 7; // the register database's default, 128 cycles
    const SHIM_S2MM0_MASTER: usize = shim::SOUTH_MASTER_START as usize + 2;
    const WORDS: u32 = 64;

    /// A source MM2S on (COL, `source_row`) streams `WORDS` words south into the shim's S2MM 0, which starts its
    /// task `park` cycles after the source's: the S2MM's STREAM_STARVATION runs (rise, length) from its start, and
    /// the words it got.
    fn drain(source_row: u8, period: u8, park: u64) -> (Vec<(u64, u64)>, usize) {
        let run = drain_run(source_row, period, park, &[]);
        (run.runs, run.words)
    }

    /// What `drain_run` saw: the S2MM's starvation runs and the words it got.
    struct Drain {
        runs: Vec<(u64, u64)>,
        words: usize,
    }

    /// `drain` with the switches of the rows in `packet` routing the stream through packet rules (the source's BD
    /// sends one packet, id 1; slot 0 routes id 1 to arbiter 0 / msel 0; the shim's S2MM master drops the header)
    /// and every other switch through a circuit route. A header that reaches the S2MM on a circuit route is one
    /// more word.
    fn drain_run(source_row: u8, period: u8, park: u64, packet: &[u8]) -> Drain {
        let route = |array: &mut TileArray, row: u8, from: usize, to: usize, drop: bool| {
            let switch = &mut array.tile_mut(COL, row).stream_switch;
            if packet.contains(&row) {
                switch.slaves[from].packet_enable = true;
                switch.configure_slave_slot(from, 0, 1 << 24 | 0x1f << 16 | 1 << 8);
                let drop = if drop { 1 << 7 } else { 0 };
                switch.configure_master_packet(to, 1 << 31 | 1 << 30 | drop | 1 << 3);
            } else {
                switch.configure_local_route(from, to);
            }
        };
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        for row in 0..=source_row {
            array.clock_mut().set_adaptive_abort_period(COL, row, period);
        }
        let s = array.tile_index(COL, 0);
        route(&mut array, 0, shim::NORTH_SLAVE_START as usize, SHIM_S2MM0_MASTER, true);
        array.tiles[s].shim_mux_s2mm_masters[0] = Some(SHIM_S2MM0_MASTER);
        let from = if source_row == 1 {
            mem_tile::DMA_SLAVE_START
        } else {
            mem_tile::NORTH_SLAVE_START
        };
        route(&mut array, 1, from as usize, mem_tile::SOUTH_MASTER_START as usize, false);
        for row in 2..=source_row {
            let from = if row == source_row {
                compute::DMA_SLAVE_START
            } else {
                compute::NORTH_SLAVE_START
            };
            route(&mut array, row, from as usize, compute::SOUTH_MASTER_START as usize, false);
        }
        let header = (!packet.is_empty() && !packet.contains(&0)) as u32;
        let src = array.tile_index(COL, source_row);
        let mut bd = BdConfig::simple_1d(0x400, WORDS * 4);
        if !packet.is_empty() {
            bd.enable_packet = true;
            bd.packet_id = 1;
        }
        array.dma_engines[src].configure_bd(0, bd).unwrap();
        let mm2s0 = array.dma_engines[src].s2mm_channel_count() as u8;
        let mut cycle = 1u64;
        array.set_dma_cycle(cycle);
        array.dma_engines[src].start_channel(mm2s0, 0).unwrap();
        for _ in 0..park {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            cycle += 1;
        }
        let _ = array.dma_engines[s].drain_trace_events();
        let start = cycle;
        array.set_dma_cycle(cycle);
        array.dma_engines[s]
            .configure_bd(0, BdConfig::simple_1d(0x1000, (WORDS + header) * 4))
            .unwrap();
        array.dma_engines[s].start_channel(0, 0).unwrap();
        let (mut runs, mut rise, mut words) = (Vec::new(), None, 0);
        for _ in 0..(WORDS as u64 + 200) {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            if array.tiles[s].stream_switch.masters[SHIM_S2MM0_MASTER].cycle_beat {
                words += 1;
            }
            for (c, e) in array.dma_engines[s].drain_trace_events() {
                if let EventType::DmaStreamStarvation { channel: 0, active } = e {
                    match (active, rise) {
                        (true, None) => rise = Some(c - start),
                        (false, Some(r)) => {
                            runs.push((r, c - start - r));
                            rise = None;
                        }
                        _ => {}
                    }
                }
            }
            cycle += 1;
        }
        Drain { runs, words }
    }

    #[test]
    fn a_parked_memtile_source_drains_with_one_starved_cycle_at_start_plus_14() {
        assert_eq!(drain(1, QUIET, 400), (vec![(14, 1)], WORDS as usize));
    }

    #[test]
    fn a_parked_compute_source_drains_with_starved_cycles_at_start_plus_14_and_23() {
        assert_eq!(drain(2, QUIET, 400), (vec![(14, 1), (23, 1)], WORDS as usize));
    }

    /// Not in the corpus: the rule's prediction for four switches.
    #[test]
    fn a_source_four_switches_up_drains_with_starved_cycles_at_14_23_and_32() {
        assert_eq!(drain(3, QUIET, 400), (vec![(14, 1), (23, 1), (32, 1)], WORDS as usize));
    }

    /// Switches kept awake, or parked for less than their abort period, hold nothing: the words run in from
    /// + 6 without a gap.
    #[test]
    fn a_parked_path_whose_switches_are_awake_drains_without_a_gap() {
        assert_eq!(drain(2, AWAKE, 400), (vec![], WORDS as usize));
        assert_eq!(drain(2, QUIET, 100), (vec![], WORDS as usize));
    }

    /// A parked path drains alike through circuit and packet routes: the gaps come from the quiet switches'
    /// holds of their first parked word and the register slices between, whichever rules route the stream
    /// (silicon: packet_flow_same_id_merge_3way, compute source through a packet-routed memtile, starves its
    /// shim S2MM at START_TASK + 14 and + 23 like the circuit compute source).
    #[test]
    fn a_parked_path_through_a_packet_route_drains_like_a_circuit_one() {
        for (source_row, packet) in [
            (2, &[1u8][..]),
            (2, &[0][..]),
            (2, &[0, 1][..]),
            (2, &[0, 1, 2][..]),
            (1, &[0][..]),
            (1, &[1][..]),
            (3, &[3][..]),
            (3, &[2][..]),
        ] {
            let run = drain_run(source_row, QUIET, 400, packet);
            let header = !packet.contains(&0) as usize;
            let case = format!("source row {source_row}, packet rows {packet:?}");
            let circuit = drain_run(source_row, QUIET, 400, &[]);
            assert_eq!(run.words, WORDS as usize + header, "{case}");
            assert_eq!(run.runs, circuit.runs, "{case}");
        }
    }

    const GO: usize = 5;

    /// What a lock-held compute S2MM's restart looks like, counted from its grant (the cycle its
    /// STALLED_LOCK falls): the memtile North master's first beat after it, the cycles the compute
    /// switch's DMA master passed the S2MM a word, and the S2MM's STREAM_STARVATION rises.
    struct Restart {
        memtile_beat: u64,
        beats: Vec<u64>,
        starved: Vec<u64>,
    }

    /// The memtile-fed lock probe's path: the memtile's MM2S 0 feeds (COL, 2)'s S2MM 0, whose BD waits on lock GO
    /// while the path fills and parks (its ingress takes words before the grant); the memtile and compute
    /// switches' abort periods are `memtile` and `compute`.
    fn lock_held_compute_restart(memtile: u8, compute_period: u8) -> Restart {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        array.clock_mut().set_adaptive_abort_period(COL, 1, memtile);
        array.clock_mut().set_adaptive_abort_period(COL, 2, compute_period);
        let m = array.tile_index(COL, 1);
        let north = mem_tile::NORTH_MASTER_START as usize;
        array.tiles[m]
            .stream_switch
            .configure_local_route(mem_tile::DMA_SLAVE_START as usize, north);
        let c = array.tile_index(COL, 2);
        let master = compute::DMA_MASTER_START as usize;
        array.tiles[c]
            .stream_switch
            .configure_local_route(compute::SOUTH_SLAVE_START as usize, master);
        array.dma_engines[c]
            .configure_bd(0, BdConfig::simple_1d(0x4000, WORDS * 4).with_acquire(GO as u8, 1))
            .unwrap();
        array.dma_engines[c].start_channel(0, 0).unwrap();
        array.dma_engines[m]
            .configure_bd(0, BdConfig::simple_1d(0x400, WORDS * 4))
            .unwrap();
        let mm2s0 = array.dma_engines[m].s2mm_channel_count() as u8;
        array.dma_engines[m].start_channel(mm2s0, 0).unwrap();
        let mut cycle = 1u64;
        for _ in 0..400 {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            cycle += 1;
        }
        let _ = array.dma_engines[c].drain_trace_events();
        array.tiles[c].locks[GO].value = 1;
        let (mut grant, mut memtile_beat, mut beats, mut starved) = (None, None, Vec::new(), Vec::new());
        for _ in 0..(WORDS as u64 + 100) {
            array.set_dma_cycle(cycle);
            array.step_data_movement(&mut host);
            if memtile_beat.is_none() && array.tiles[m].stream_switch.masters[north].cycle_beat {
                memtile_beat = Some(cycle);
            }
            if array.tiles[c].stream_switch.masters[master].cycle_beat {
                beats.push(cycle);
            }
            for (at, e) in array.dma_engines[c].drain_trace_events() {
                match e {
                    EventType::DmaStalledLock { channel: 0, active: false } => grant = grant.or(Some(at)),
                    EventType::DmaStreamStarvation { channel: 0, active: true } => starved.push(at),
                    _ => {}
                }
            }
            cycle += 1;
        }
        let g = grant.expect("the S2MM got its lock");
        Restart {
            memtile_beat: memtile_beat.expect("the memtile restarted") - g,
            beats: beats.iter().map(|b| b - g).collect(),
            starved: starved.iter().map(|s| s - g).collect(),
        }
    }

    /// The restart's gaps: cycles without a word between its first and last, counted from its first.
    fn restart_gaps(beats: &[u64]) -> Vec<u64> {
        (beats[0]..*beats.last().unwrap())
            .filter(|c| !beats.contains(c))
            .map(|c| c - beats[0])
            .collect()
    }

    /// The quiet memtile's hold of its first parked word, seen at the compute S2MM: one gap after the 6
    /// words parked between the memtile's master and the S2MM (compute South slave 2 stages + DMA master 1,
    /// 2 words each). Silicon (turns_walkers, the memtile-fed S2MM 0 restarts): r6 g1 r42 in all 214 split
    /// restarts, and a split exactly when the memtile switch saw no crossing for 128 cycles. With both switches
    /// awake the restart has no gap.
    #[test]
    fn a_lock_held_compute_s2mm_restart_has_a_gap_six_words_in_when_the_memtile_was_quiet() {
        for compute_period in [QUIET, AWAKE] {
            let r = lock_held_compute_restart(QUIET, compute_period);
            assert_eq!(restart_gaps(&r.beats), vec![6], "compute period {compute_period}: {:?}", r.beats);
        }
        let awake = lock_held_compute_restart(AWAKE, AWAKE);
        assert_eq!(restart_gaps(&awake.beats), Vec::<u64>::new(), "awake: {:?}", awake.beats);
    }

    /// Trace stamp of the memtile's timer minus the compute memory module's for one cycle, both started by one
    /// broadcast from below the memtile (the probes' timer start): the start reaches row 2 one vertical hop
    /// after row 1, each module adds its intra-tile offset, and a later start reads earlier. The memtile against
    /// the row-2 core timer is the measured 0 (`per_hop_vertical` + core offset - memtile offset: the memtile
    /// North master and the row-2 South slave date one crossing's first word alike); the memory module adds its
    /// offset against the core.
    fn memtile_minus_compute_memory_stamp() -> u64 {
        use xdna_archspec::aie2::timing as bt;
        let memtile_vs_core = bt::BROADCAST_PER_HOP_VERTICAL as i64
            + bt::BROADCAST_INTRA_TILE_CORE_OFFSET as i64
            - bt::BROADCAST_INTRA_TILE_MEMTILE_OFFSET as i64;
        let memory_vs_core =
            bt::BROADCAST_INTRA_TILE_MEM_OFFSET as i64 - bt::BROADCAST_INTRA_TILE_CORE_OFFSET as i64;
        (memtile_vs_core + memory_vs_core) as u64
    }

    /// The memtile North master's first beat after the grant: + 6 with both switches awake, + 7 with one of
    /// them quiet, + 8 with both (silicon, memtile-fed lock probes mq / mr, one value per level in every run):
    /// the S2MM's pull reaches the memtile one stage a cycle, and each quiet switch holds it once. The silicon
    /// numbers are a memtile-timer stamp minus a compute-memory-module stamp (the grant), two timers, so the
    /// model's cycles are read through the same skew: + 5 / + 6 / + 7 native, + 1 between the timers. (Read
    /// without the skew this looked like a memtile restarting one cycle early; mq on the trace, 1617c52:
    /// Nf - G 7 / 8 for finish 55 / 56 in all 17 runs, silicon's values.)
    #[test]
    fn the_memtile_restarts_six_seven_or_eight_cycles_after_the_grant() {
        let skew = memtile_minus_compute_memory_stamp();
        assert_eq!(skew, 1);
        assert_eq!(lock_held_compute_restart(AWAKE, AWAKE).memtile_beat + skew, 6);
        assert_eq!(lock_held_compute_restart(QUIET, AWAKE).memtile_beat + skew, 7);
        assert_eq!(lock_held_compute_restart(AWAKE, QUIET).memtile_beat + skew, 7);
        assert_eq!(lock_held_compute_restart(QUIET, QUIET).memtile_beat + skew, 8);
    }

    /// Silicon (the same probes): the gap is a STREAM_STARVATION cycle at grant + 8 with only the memtile quiet,
    /// + 9 with both (mr memtile side, 61 runs).
    #[test]
    fn the_restart_gap_starves_the_s2mm_at_grant_plus_8_or_9() {
        assert!(lock_held_compute_restart(QUIET, AWAKE).starved.contains(&8));
        assert!(lock_held_compute_restart(QUIET, QUIET).starved.contains(&9));
    }
}

// -- Where a circuit stream's ports run and stall: the stage-separation rows --------------------------------
//
// Silicon (NPU1, stage-separation probe, three rounds identical): a circuit stream from (c,2)'s MM2S north to an
// S2MM, traced at the source switch's DMA slave, its North master and the next switch's North master. A quiet
// switch's hold at a port boundary, travelling back through register slices of 2 words a stage cycle by cycle,
// gives the source master a pattern of its own: two hops with both far switches quiet put one gap on the source
// slave per hold, but only the first on the source master (its slices absorb the second), and none on the hop
// master. A fresh master into an awake switch adds nothing (latency 4: no per-master first-word charge).
mod stage_separation {
    use super::*;
    use crate::device::dma::BdConfig;
    use crate::device::host_memory::HostMemory;
    use xdna_archspec::aie2::stream_switch::compute;

    const COL: u8 = 1;
    const AWAKE: u8 = 12; // 2^12 idle cycles: never engages within a test
    const GATED: u8 = 3; // 2^3: engaged after the warm-up
    const GO: usize = 5;

    /// Cycles a port moved a word: the source switch's DMA 0 slave, its North master, and the North master of
    /// every switch between it and the receiver.
    struct Beats {
        slave: Vec<u32>,
        masters: Vec<Vec<u32>>,
    }

    /// One BD of `words` words from (COL, 2)'s MM2S 0 north on circuit routes into (COL, `receiver`)'s S2MM 0,
    /// held on the GO lock through a warm-up that engages the switches of the rows in `quiet`.
    fn circuit_north(words: u32, receiver: u8, quiet: &[u8]) -> Beats {
        let mut array = TileArray::npu1();
        let mut host = HostMemory::new();
        array.clock_mut().ungate_all();
        for row in 2..=receiver {
            let period = if quiet.contains(&row) { GATED } else { AWAKE };
            array.clock_mut().set_adaptive_abort_period(COL, row, period);
            let from = if row == 2 {
                compute::DMA_SLAVE_START
            } else {
                compute::SOUTH_SLAVE_START
            };
            let to = if row == receiver {
                compute::DMA_MASTER_START
            } else {
                compute::NORTH_MASTER_START
            };
            array
                .tile_mut(COL, row)
                .stream_switch
                .configure_local_route(from as usize, to as usize);
        }
        let rx = array.tile_index(COL, receiver);
        array.dma_engines[rx]
            .configure_bd(0, BdConfig::simple_1d(0x4000, 4096))
            .unwrap();
        array.dma_engines[rx].start_channel(0, 0).unwrap();
        let src = array.tile_index(COL, 2);
        let bd = BdConfig::simple_1d(0x400, words * 4).with_acquire(GO as u8, 1);
        array.dma_engines[src].configure_bd(1, bd).unwrap();
        array.dma_engines[src].start_channel(2, 1).unwrap(); // combined channel 2 = MM2S 0
        for _ in 0..40 {
            array.step_data_movement(&mut host);
        }
        for row in 2..=receiver {
            assert_eq!(
                array.clock().is_adaptive_ss_engaged(COL, row),
                quiet.contains(&row),
                "({COL},{row}) at GO"
            );
        }
        array.tiles[src].locks[GO].value = 1;
        let hops: Vec<usize> = (2..receiver).map(|row| array.tile_index(COL, row)).collect();
        let north = compute::NORTH_MASTER_START as usize;
        let mut beats = Beats { slave: Vec::new(), masters: vec![Vec::new(); hops.len()] };
        for step in 0..400 {
            array.step_data_movement(&mut host);
            if array.tiles[src].stream_switch.slaves[compute::DMA_SLAVE_START as usize].cycle_beat {
                beats.slave.push(step);
            }
            for (k, &t) in hops.iter().enumerate() {
                if array.tiles[t].stream_switch.masters[north].cycle_beat {
                    beats.masters[k].push(step);
                }
            }
            if beats.masters.last().unwrap().len() == words as usize {
                return beats;
            }
        }
        panic!("the stream did not arrive");
    }

    /// Run / gap string of a port's beats, e.g. "r8 g1 r24".
    fn rg(beats: &[u32]) -> String {
        let mut out = Vec::new();
        let mut run = 1;
        for w in beats.windows(2) {
            if w[1] == w[0] + 1 {
                run += 1;
            } else {
                out.push(format!("r{run} g{}", w[1] - w[0] - 1));
                run = 1;
            }
        }
        out.push(format!("r{run}"));
        out.join(" ")
    }

    /// (first, last) word's cycles from the source slave to `master`.
    fn latency(slave: &[u32], master: &[u32]) -> (u32, u32) {
        (master[0] - slave[0], master.last().unwrap() - slave.last().unwrap())
    }

    /// sc2: two hops, both far switches quiet, 32 words.
    #[test]
    fn two_quiet_hops_gap_the_source_master_once_and_the_hop_master_never() {
        let b = circuit_north(32, 4, &[3, 4]);
        assert_eq!(rg(&b.slave), "r8 g1 r8 g1 r16", "source slave");
        assert_eq!(rg(&b.masters[0]), "r8 g1 r24", "source master");
        assert_eq!(rg(&b.masters[1]), "r32", "hop master");
        assert_eq!(latency(&b.slave, &b.masters[0]), (5, 4), "source slave -> source master");
        assert_eq!(latency(&b.slave, &b.masters[1]), (10, 8), "source slave -> hop master");
    }

    /// sf1: a master that has not carried a word for a long time, into an awake switch: 4 cycles, no charge.
    #[test]
    fn a_fresh_master_into_an_awake_switch_takes_four_cycles() {
        let b = circuit_north(16, 3, &[]);
        assert_eq!(rg(&b.slave), "r16");
        assert_eq!(rg(&b.masters[0]), "r16");
        assert_eq!(latency(&b.slave, &b.masters[0]), (4, 4));
    }

    /// c: one hop, source and far switch quiet.
    #[test]
    fn one_quiet_hop_gaps_the_source_slave_and_not_its_master() {
        let b = circuit_north(16, 3, &[2, 3]);
        assert_eq!(rg(&b.slave), "r8 g1 r8", "source slave");
        assert_eq!(rg(&b.masters[0]), "r16", "source master");
        assert_eq!(latency(&b.slave, &b.masters[0]), (5, 4));
    }
}
