use super::*;

/// Let `port`'s words move as far toward its output as they can: cycles in which nothing enters.
fn settle(port: &mut StreamPort) {
    for _ in 0..port.stage_count() {
        port.begin_cycle();
        port.advance();
    }
    port.begin_cycle();
}

#[test]
fn test_stream_port_fifo() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));

    assert!(!port.has_data());
    assert!(port.can_accept());

    port.push(0xDEADBEEF);
    assert!(port.has_data());
    assert_eq!(port.peek(), None, "a word leaves no earlier than the cycle after it entered");
    settle(&mut port);
    assert_eq!(port.peek(), Some(0xDEADBEEF));

    let data = port.pop();
    assert_eq!(data, Some(0xDEADBEEF));
    assert!(!port.has_data());
}

#[test]
fn test_stream_port_backpressure() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));

    // Fill the port, a word a cycle
    for w in 0..8 {
        port.begin_cycle();
        port.push(w);
        port.advance();
    }
    port.begin_cycle();

    assert!(port.is_full());
    assert!(!port.push(0xFFFFFFFF)); // Should fail
}

/// A stage takes one word a cycle, and only if it had room at the start of the cycle (registered
/// ready): a word leaving in the same cycle frees no room until the next.
#[test]
fn a_stage_takes_one_word_a_cycle_and_has_a_registered_ready() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));
    assert_eq!(port.stage_count(), 1);
    assert!(port.push(1));
    assert!(!port.push(2), "one word a cycle");
    port.begin_cycle();
    assert!(port.push(2));
    port.begin_cycle();
    assert!(!port.can_accept(), "full at the start of the cycle");
    assert_eq!(port.pop(), Some(1));
    assert!(!port.can_accept(), "the word that left frees no room this cycle");
    assert_eq!(port.pop(), None, "one word leaves a cycle");
    port.begin_cycle();
    assert!(port.push(3));
}

/// Every port type's depth is its latency's worth of 2-word register slices (AM020 ch.2 latency and
/// depth per port type), and a route's latency is its slave's stages plus its master's.
#[test]
fn every_port_is_latency_slices_of_two_words() {
    use xdna_archspec::aie2::timing::*;
    let types = [
        PortType::North,
        PortType::South,
        PortType::Dma(0),
        PortType::Core,
        PortType::TileCtrl,
        PortType::Trace,
    ];
    for dir in [PortDirection::Slave, PortDirection::Master] {
        for t in types {
            let (stages, words) = port_stages(dir, t);
            let depth = match dir {
                PortDirection::Slave => STREAM_LOCAL_SLAVE_FIFO_DEPTH,
                PortDirection::Master if t.is_external() => STREAM_EXTERNAL_MASTER_FIFO_DEPTH,
                PortDirection::Master => STREAM_LOCAL_MASTER_FIFO_DEPTH,
            } as usize;
            assert_eq!(words, 2, "{dir:?} {t:?}");
            assert_eq!(stages * words, depth, "{dir:?} {t:?}");
        }
    }
    let stages = |d, t| port_stages(d, t).0 as u8;
    let (s, m) = (PortDirection::Slave, PortDirection::Master);
    assert_eq!(stages(s, PortType::Dma(0)) + stages(m, PortType::Core), STREAM_LOCAL_TO_LOCAL_LATENCY);
    assert_eq!(stages(s, PortType::Dma(0)) + stages(m, PortType::North), STREAM_LOCAL_TO_EXTERNAL_LATENCY);
    assert_eq!(stages(s, PortType::South) + stages(m, PortType::North), STREAM_EXTERNAL_TO_EXTERNAL_LATENCY);
    assert_eq!(stages(s, PortType::South) + stages(m, PortType::Dma(0)), STREAM_EXTERNAL_TO_LOCAL_LATENCY);
    assert_eq!(
        port_stages(m, PortType::Fifo),
        (1, STREAM_SWITCH_FIFO_DEPTH as usize),
        "the switch FIFO is one store"
    );
}

/// PORT_RUNNING (`cycle_beat`) watches a stream-switch port's ONE external
/// AXI4-Stream interface. A SLAVE port's interface is its input (the push from
/// upstream); the pop that drains it into the internal crossbar is NOT an
/// external handshake and must not beat. Otherwise a word buffered for >=1
/// cycle (push on cycle N, crossbar-pop on cycle M>N) double-counts, breaking
/// the HW law `sum(PORT_RUNNING) == words`. Derived from the master/slave port
/// selection in `Stream_Switch_Event_Port_Selection` (AM025) -- see #140.
#[test]
fn slave_port_beats_on_external_push_not_internal_pop() {
    let mut port = StreamPort::new(0, PortDirection::Slave, PortType::South);

    // External input handshake (upstream -> slave): beats.
    port.cycle_beat = false;
    port.push(0xAA);
    assert!(port.cycle_beat, "slave beats on its external input (push)");

    // Cycles later the crossbar drains it (begin_cycle clears cycle_beat).
    settle(&mut port);
    assert_eq!(port.pop(), Some(0xAA));
    assert!(!port.cycle_beat, "slave must NOT beat on the internal crossbar pop (not an external handshake)");
}

/// A MASTER port's external interface is its output (the pop driving
/// downstream). The crossbar push that fills it is internal and must not beat.
#[test]
fn master_port_beats_on_external_pop_not_internal_push() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::South);

    // Internal crossbar fill (crossbar -> master): must NOT beat.
    port.cycle_beat = false;
    port.push(0xBB);
    assert!(
        !port.cycle_beat,
        "master must NOT beat on the internal crossbar push (not an external handshake)"
    );

    // Cycles later the master drives the word downstream: external pop beats.
    settle(&mut port);
    assert_eq!(port.pop(), Some(0xBB));
    assert!(port.cycle_beat, "master beats on its external output (pop)");
}

#[test]
fn test_stream_switch_compute() {
    let ss = StreamSwitch::new_compute_tile(1, 2);

    // Per AM025 AIE_TILE_MODULE: Compute tile has 2 DMA channels (0-1).
    // S2MM (slaves) and MM2S (masters) are at the same channel indices.
    assert!(ss.dma_slave(0).is_some(), "Should have DMA S2MM channel 0");
    assert!(ss.dma_slave(1).is_some(), "Should have DMA S2MM channel 1");
    assert!(ss.dma_master(0).is_some(), "Should have DMA MM2S channel 0");
    assert!(ss.dma_master(1).is_some(), "Should have DMA MM2S channel 1");

    // Verify port counts per AM025 CORE_MODULE/STREAM_SWITCH (matches aie-rt AieMlTileStrmMstr/Slv):
    // Masters: 0=Core, 1-2=DMA(2), 3=Tile_Ctrl, 4=FIFO0, 5-8=South(4), 9-12=West(4),
    //          13-18=North(6), 19-22=East(4) = 23 total
    // Slaves:  0=Core, 1-2=DMA(2), 3=Tile_Ctrl, 4=FIFO0, 5-10=South(6), 11-14=West(4),
    //          15-18=North(4), 19-22=East(4), 23-24=Trace(2) = 25 total
    assert_eq!(ss.masters.len(), 23);
    assert_eq!(ss.slaves.len(), 25);
}

#[test]
fn test_stream_switch_mem_tile() {
    let ss = StreamSwitch::new_mem_tile(0, 1);

    // Per AM025 MEMORY_TILE_MODULE: MemTile has 6 DMA channels (0-5).
    for i in 0..6 {
        assert!(ss.dma_slave(i).is_some(), "Should have DMA S2MM channel {}", i);
        assert!(ss.dma_master(i).is_some(), "Should have DMA MM2S channel {}", i);
    }

    // Verify port counts per AM025:
    // Masters: 0-5=DMA, 6=Tile_Ctrl, 7-10=South(4), 11-16=North(6) = 17 total
    // Slaves: 0-5=DMA, 6=Tile_Ctrl, 7-12=South(6), 13-16=North(4), 17=Trace = 18 total
    assert_eq!(ss.masters.len(), 17);
    assert_eq!(ss.slaves.len(), 18);

    // Verify asymmetric N/S connectivity (key architectural feature)
    let south_masters = ss.masters.iter().filter(|p| matches!(p.port_type, PortType::South)).count();
    let south_slaves = ss.slaves.iter().filter(|p| matches!(p.port_type, PortType::South)).count();
    let north_masters = ss.masters.iter().filter(|p| matches!(p.port_type, PortType::North)).count();
    let north_slaves = ss.slaves.iter().filter(|p| matches!(p.port_type, PortType::North)).count();

    assert_eq!(south_masters, 4, "MemTile should have 4 South masters");
    assert_eq!(south_slaves, 6, "MemTile should have 6 South slaves");
    assert_eq!(north_masters, 6, "MemTile should have 6 North masters");
    assert_eq!(north_slaves, 4, "MemTile should have 4 North slaves");
}

#[test]
fn test_stream_switch_shim() {
    let ss = StreamSwitch::new_shim_tile(0);

    // Shim should be at row 0
    assert_eq!(ss.row, 0);

    // Verify port counts per AM025 PL_MODULE:
    // Masters: 0=Ctrl, 1=FIFO, 2-7=South(6), 8-11=West(4), 12-17=North(6), 18-21=East(4) = 22 total
    // Slaves: 0=Ctrl, 1=FIFO, 2-9=South(8), 10-13=West(4), 14-17=North(4), 18-21=East(4), 22=Trace = 23 total
    assert_eq!(ss.masters.len(), 22, "Shim should have 22 master ports");
    assert_eq!(ss.slaves.len(), 23, "Shim should have 23 slave ports");

    // Verify 6 North masters for connecting to MemTile
    let north_masters = ss.masters.iter().filter(|p| matches!(p.port_type, PortType::North)).count();
    assert_eq!(north_masters, 6, "Shim should have 6 North masters");
}

#[test]
fn test_route_configuration() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));

    assert!(!port.enabled);

    port.set_route(1, 2, 3);
    assert!(port.enabled);
    assert_eq!(port.route_to, Some((1, 2, 3)));

    port.clear_route();
    assert!(!port.enabled);
    assert!(port.route_to.is_none());
}

#[test]
fn test_stream_packet() {
    let pkt = StreamPacket::new(0xCAFEBABE, 0, 1, 2, 1, 2, 3);

    assert_eq!(pkt.data, 0xCAFEBABE);
    assert_eq!(pkt.src_col, 0);
    assert_eq!(pkt.dest_col, 1);
    assert!(!pkt.is_last);

    let pkt_last = pkt.with_last();
    assert!(pkt_last.is_last);
}

#[test]
fn test_local_route() {
    let route = LocalRoute::new(0, 1);
    assert_eq!(route.slave_idx, 0);
    assert_eq!(route.master_idx, 1);
    assert!(route.enabled);
}

#[test]
fn test_configure_local_route() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    assert_eq!(ss.local_route_count(), 0);

    // Configure route from slave 0 to master 0
    ss.configure_local_route(0, 0);
    assert_eq!(ss.local_route_count(), 1);

    // Duplicate route should not be added
    ss.configure_local_route(0, 0);
    assert_eq!(ss.local_route_count(), 1);

    // Different route should be added
    ss.configure_local_route(1, 1);
    assert_eq!(ss.local_route_count(), 2);
}

/// One cycle of a switch on its own: latch the stages' readies, move the words. Pushes into its
/// slaves and pops from its masters after it happen in the same cycle.
fn tick(ss: &mut StreamSwitch) -> usize {
    ss.begin_routing_cycle();
    ss.step()
}

/// Cycles from a word entering `slave` until it may leave `master` (the crossing's latency).
fn crossing_latency(ss: &mut StreamSwitch, slave: usize, master: usize) -> usize {
    assert!(ss.slaves[slave].push(0xDEAD_BEEF));
    for cycle in 1..=10 {
        tick(ss);
        if ss.masters[master].pop() == Some(0xDEAD_BEEF) {
            return cycle;
        }
    }
    panic!("the word never crossed");
}

/// AM020 ch.2: a local -> local crossing takes 3 cycles (local slave 2, local master 1), local ->
/// external 4 (external master 2), and external -> external 4 (external slave 2): one cycle a
/// register slice, so a word may leave the master `latency` cycles after it entered the slave.
#[test]
fn a_word_crosses_in_one_cycle_a_stage() {
    use xdna_archspec::aie2::stream_switch::compute;
    use xdna_archspec::aie2::timing::{
        STREAM_EXTERNAL_TO_EXTERNAL_LATENCY, STREAM_LOCAL_TO_EXTERNAL_LATENCY, STREAM_LOCAL_TO_LOCAL_LATENCY,
    };
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0); // Core -> Core
    assert_eq!(crossing_latency(&mut ss, 0, 0), STREAM_LOCAL_TO_LOCAL_LATENCY as usize);
    let (dma, north) = (compute::DMA_SLAVE_START as usize, compute::NORTH_MASTER_START as usize);
    ss.configure_local_route(dma, north);
    assert_eq!(crossing_latency(&mut ss, dma, north), STREAM_LOCAL_TO_EXTERNAL_LATENCY as usize);
    let (south, north2) = (compute::SOUTH_SLAVE_START as usize, north + 1);
    ss.configure_local_route(south, north2);
    assert_eq!(crossing_latency(&mut ss, south, north2), STREAM_EXTERNAL_TO_EXTERNAL_LATENCY as usize);
}

#[test]
fn test_switch_step_multiple_routes() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Configure two routes (both local->local)
    ss.configure_local_route(0, 0);
    ss.configure_local_route(1, 1);

    // Put data in both slave ports
    ss.slaves[0].push(0x11111111);
    ss.slaves[1].push(0x22222222);

    for _ in 0..xdna_archspec::aie2::timing::STREAM_LOCAL_TO_LOCAL_LATENCY {
        tick(&mut ss);
    }

    assert_eq!(ss.masters[0].pop(), Some(0x11111111));
    assert_eq!(ss.masters[1].pop(), Some(0x22222222));
}

/// Words a producer pushing every cycle gets into a crossing whose master is never drained, and the
/// words each port then holds.
fn fill_crossing(ss: &mut StreamSwitch, slave: usize, master: usize) -> usize {
    let mut accepted = 0;
    for i in 0..64u32 {
        if ss.slaves[slave].push(i) {
            accepted += 1;
        }
        tick(ss);
    }
    assert_eq!(ss.masters[master].occupancy(), ss.masters[master].capacity());
    assert_eq!(ss.slaves[slave].occupancy(), ss.slaves[slave].capacity());
    accepted
}

/// A crossing stores its two ports' words and no more (AM020 ch.2; silicon R4-D3 / absorb: 8 words
/// an external crossing, 6 local to local).
#[test]
fn a_crossing_holds_its_slave_and_master_words() {
    use xdna_archspec::aie2::stream_switch::compute;
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);
    assert_eq!(fill_crossing(&mut ss, 0, 0), 6);
    let (south, north) = (compute::SOUTH_SLAVE_START as usize, compute::NORTH_MASTER_START as usize);
    ss.configure_local_route(south, north);
    assert_eq!(fill_crossing(&mut ss, south, north), 8);
}

/// Back-pressure is registered: a slot the master frees reaches the slave's input one stage a
/// cycle later, and only one slot comes free.
#[test]
fn a_freed_master_slot_reaches_the_slave_input_one_stage_a_cycle() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);
    fill_crossing(&mut ss, 0, 0);
    ss.begin_routing_cycle();
    assert!(ss.masters[0].pop().is_some());
    ss.step();
    // master (1 stage) <- slave stage 1 <- slave stage 0: each takes the word in front of it one
    // cycle after the one in front had room at the start of a cycle.
    let mut waited = 0;
    loop {
        waited += 1;
        ss.begin_routing_cycle();
        if ss.slaves[0].push(99) {
            break;
        }
        ss.step();
        assert!(waited < 10);
    }
    assert_eq!(waited, 3, "the master took a word, then slave stage 1, then stage 0 had room");
    ss.step();
    tick(&mut ss);
    assert!(!ss.slaves[0].can_accept(), "and only one slot came free");
}

#[test]
fn test_switch_step_no_data() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);

    // No data in slave - step does nothing
    let forwarded = tick(&mut ss);
    assert_eq!(forwarded, 0);
}

#[test]
fn test_has_pending_local() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);

    assert!(!ss.has_pending_local());

    ss.slaves[0].push(0x12345678);
    assert!(ss.has_pending_local());

    // Crossing the slave's stages: still pending.
    tick(&mut ss);
    assert!(ss.has_pending_local(), "the word is still in the slave");

    // In the master: no longer local work.
    tick(&mut ss);
    assert!(ss.masters[0].has_data());
    assert!(!ss.has_pending_local(), "the slave is empty");
}

#[test]
fn test_remove_local_route() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    ss.configure_local_route(0, 0);
    ss.configure_local_route(1, 1);
    assert_eq!(ss.local_route_count(), 2);

    ss.remove_local_route(0, 0);
    assert_eq!(ss.local_route_count(), 1);

    ss.clear_local_routes();
    assert_eq!(ss.local_route_count(), 0);
}

// ========================================================================
// Circuit-mode Multicast Tests
// ========================================================================

#[test]
fn test_circuit_multicast_one_slave_two_masters() {
    // One slave port routes to two master ports (multicast).
    // Both masters should receive the same word, in the same cycle.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0); // slave 0 -> master 0
    ss.configure_local_route(0, 1); // slave 0 -> master 1 (multicast)

    ss.slaves[0].push_with_tlast(0xCAFEBABE, false);
    tick(&mut ss);
    tick(&mut ss);
    assert!(!ss.slaves[0].has_data(), "Slave data should be consumed once");
    assert!(ss.masters[0].has_data() && ss.masters[1].has_data(), "a copy in each master");
    tick(&mut ss);
    assert_eq!(ss.masters[0].pop(), Some(0xCAFEBABE), "Master 0 should get multicast data");
    assert_eq!(ss.masters[1].pop(), Some(0xCAFEBABE), "Master 1 should get multicast data");
}

#[test]
fn test_circuit_multicast_preserves_tlast() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);
    ss.configure_local_route(0, 1);

    // Push word with TLAST
    ss.slaves[0].push_with_tlast(0xDEAD0001, true);

    for _ in 0..xdna_archspec::aie2::timing::STREAM_LOCAL_TO_LOCAL_LATENCY {
        tick(&mut ss);
    }

    // Both should get data with TLAST preserved
    let (d0, t0) = ss.masters[0].pop_with_tlast().unwrap();
    let (d1, t1) = ss.masters[1].pop_with_tlast().unwrap();
    assert_eq!(d0, 0xDEAD0001);
    assert_eq!(d1, 0xDEAD0001);
    assert!(t0, "Master 0 should see TLAST");
    assert!(t1, "Master 1 should see TLAST");
}

#[test]
fn test_circuit_multicast_multiple_words() {
    // Stream 4 words through a multicast route, verify all arrive at both destinations.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);
    ss.configure_local_route(0, 1);

    let words = [0x11111111u32, 0x22222222, 0x33333333, 0x44444444];
    let mut feed = words.iter().copied().peekable();
    let mut received_0 = Vec::new();
    let mut received_1 = Vec::new();
    for _ in 0..40 {
        tick(&mut ss);
        if let Some(&w) = feed.peek() {
            if ss.slaves[0].push(w) {
                feed.next();
            }
        }
        if let Some(w) = ss.masters[0].pop() {
            received_0.push(w);
        }
        if let Some(w) = ss.masters[1].pop() {
            received_1.push(w);
        }
    }

    // Verify all words arrived at both masters in order
    assert_eq!(received_0, words.to_vec(), "Master 0 should get all multicast words in order");
    assert_eq!(received_1, words.to_vec(), "Master 1 should get all multicast words in order");
}

// ========================================================================
// Packet Header Tests
// ========================================================================

#[test]
fn test_packet_header_new() {
    let header = PacketHeader::new(5, 2, 3);
    assert_eq!(header.stream_id, 5);
    assert_eq!(header.src_col, 2);
    assert_eq!(header.src_row, 3);
    assert_eq!(header.packet_type, PacketType::Data);
}

#[test]
fn test_packet_header_with_type() {
    let header = PacketHeader::new(10, 1, 2).with_type(PacketType::Control);
    assert_eq!(header.stream_id, 10);
    assert_eq!(header.packet_type, PacketType::Control);
}

#[test]
fn test_packet_header_encode_decode() {
    let original = PacketHeader::new(7, 3, 4);
    let encoded = original.encode();
    let (decoded, parity_ok) = PacketHeader::decode(encoded);

    assert!(parity_ok, "Parity check should pass");
    assert_eq!(decoded.stream_id, original.stream_id);
    assert_eq!(decoded.src_col, original.src_col);
    assert_eq!(decoded.src_row, original.src_row);
    assert_eq!(decoded.packet_type, original.packet_type);
}

#[test]
fn test_packet_header_encode_decode_all_types() {
    for ptype in [PacketType::Data, PacketType::Control, PacketType::Config, PacketType::Trace] {
        let original = PacketHeader::new(15, 5, 6).with_type(ptype);
        let encoded = original.encode();
        let (decoded, parity_ok) = PacketHeader::decode(encoded);

        assert!(parity_ok);
        assert_eq!(decoded.packet_type, ptype);
    }
}

#[test]
fn test_packet_header_field_masks() {
    // Test with maximum values for each field
    let header = PacketHeader {
        stream_id: 0x1F, // 5 bits max
        packet_type: PacketType::Reserved,
        src_row: 0x1F,   // 5 bits max
        src_col: 0x7F,   // 7 bits max
        ooo_bd_id: 0x3F, // 6 bits max
    };

    let encoded = header.encode();
    let (decoded, _) = PacketHeader::decode(encoded);

    assert_eq!(decoded.stream_id, 0x1F);
    assert_eq!(decoded.src_row, 0x1F);
    assert_eq!(decoded.src_col, 0x7F);
    assert_eq!(decoded.ooo_bd_id, 0x3F);
}

#[test]
fn test_packet_header_parity_error() {
    let header = PacketHeader::new(5, 2, 3);
    let mut encoded = header.encode();

    // Flip a bit to corrupt parity
    encoded ^= 0x100;

    let (_, parity_ok) = PacketHeader::decode(encoded);
    assert!(!parity_ok, "Parity should fail after bit flip");
}

// ========================================================================
// Packet Switch Tests
// ========================================================================

#[test]
fn test_packet_switch_new() {
    let ps = PacketSwitch::new();
    assert_eq!(ps.route_count(), 0);
    assert!(!ps.in_packet());
}

#[test]
fn test_packet_switch_add_route() {
    let mut ps = PacketSwitch::new();

    ps.add_route(5, 0);
    assert_eq!(ps.route_count(), 1);

    // Adding same stream ID adds to existing route
    ps.add_route(5, 1);
    assert_eq!(ps.route_count(), 1);

    // Lookup should return both ports
    let dests = ps.lookup(5).unwrap();
    assert_eq!(dests.len(), 2);
    assert!(dests.contains(&0));
    assert!(dests.contains(&1));
}

#[test]
fn test_packet_switch_multicast_route() {
    let mut ps = PacketSwitch::new();

    ps.add_multicast_route(10, vec![0, 1, 2]);
    assert_eq!(ps.route_count(), 1);

    let dests = ps.lookup(10).unwrap();
    assert_eq!(dests, &[0, 1, 2]);
}

#[test]
fn test_packet_switch_lookup_not_found() {
    let ps = PacketSwitch::new();
    assert!(ps.lookup(5).is_none());
}

#[test]
fn test_packet_switch_remove_route() {
    let mut ps = PacketSwitch::new();

    ps.add_route(5, 0);
    ps.add_route(10, 1);
    assert_eq!(ps.route_count(), 2);

    ps.remove_route(5);
    assert_eq!(ps.route_count(), 1);
    assert!(ps.lookup(5).is_none());
    assert!(ps.lookup(10).is_some());
}

#[test]
fn test_packet_switch_process_header() {
    let mut ps = PacketSwitch::new();
    ps.add_route(5, 2);

    let header = PacketHeader::new(5, 1, 3);
    let encoded = header.encode();

    let result = ps.process_header(encoded);
    assert!(result.is_some());

    let (decoded, dests) = result.unwrap();
    assert_eq!(decoded.stream_id, 5);
    assert_eq!(dests, vec![2]);

    // Should be in packet now
    assert!(ps.in_packet());
    assert!(ps.has_arb_delay());
}

#[test]
fn test_packet_switch_process_header_no_route() {
    let mut ps = PacketSwitch::new();
    // No routes configured

    let header = PacketHeader::new(5, 1, 3);
    let encoded = header.encode();

    let result = ps.process_header(encoded);
    assert!(result.is_none(), "Should return None for unknown stream ID");
}

#[test]
fn test_packet_switch_arb_delay() {
    let mut ps = PacketSwitch::new();
    ps.add_route(5, 0);

    let header = PacketHeader::new(5, 1, 2);
    ps.process_header(header.encode());

    // With 1-cycle overhead, first tick should complete
    assert!(ps.has_arb_delay());

    // Tick until complete (may be immediate if overhead is 1)
    while ps.has_arb_delay() {
        ps.tick_arb_delay();
    }
    assert!(!ps.has_arb_delay());
}

#[test]
fn test_packet_switch_complete_packet() {
    let mut ps = PacketSwitch::new();
    ps.add_route(5, 0);

    let header = PacketHeader::new(5, 1, 2);
    ps.process_header(header.encode());

    // Count some data words
    ps.count_data_word();
    ps.count_data_word();
    ps.count_data_word();

    // Complete packet
    let result = ps.complete_packet();
    assert!(result.is_some());

    let (completed_header, word_count) = result.unwrap();
    assert_eq!(completed_header.stream_id, 5);
    assert_eq!(word_count, 3);

    // No longer in packet
    assert!(!ps.in_packet());
}

#[test]
fn test_packet_type_from_u8() {
    assert_eq!(PacketType::from_u8(0), PacketType::Data);
    assert_eq!(PacketType::from_u8(1), PacketType::Control);
    assert_eq!(PacketType::from_u8(2), PacketType::Config);
    assert_eq!(PacketType::from_u8(3), PacketType::Trace);
    assert_eq!(PacketType::from_u8(4), PacketType::Reserved);
    assert_eq!(PacketType::from_u8(7), PacketType::Reserved);
}

// ========================================================================
// Arbiter Locking Tests
// ========================================================================

/// Helper: build a slave slot register value.
/// Layout: id[28:24], mask[20:16], enable[8], msel[5:4], arbiter[2:0]
fn make_slot_reg(pkt_id: u8, mask: u8, msel: u8, arbiter: u8) -> u32 {
    ((pkt_id as u32) << 24) | ((mask as u32) << 16) | (1 << 8) | ((msel as u32) << 4) | (arbiter as u32)
}

/// Helper: build a master packet config register value.
/// Layout: enable[31], packet_enable[30], drop_header[7], msel_enable[6:3], arbiter[2:0]
fn make_master_pkt_reg(arbiter: u8, msel_enable: u8, drop_header: bool) -> u32 {
    (1 << 31)
        | (1 << 30)
        | if drop_header { 1 << 7 } else { 0 }
        | ((msel_enable as u32) << 3)
        | (arbiter as u32)
}

#[test]
fn test_arbiter_lock_prevents_interleave() {
    // Two slaves route through the SAME arbiter to the same master.
    // With locking, one completes its full packet before the other starts.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Enable packet mode on trace slave ports
    ss.slaves[23].packet_enable = true;
    ss.slaves[24].packet_enable = true;
    // Slave 23 (core trace): pkt_id=1, arbiter=0, msel=0
    ss.configure_slave_slot(23, 0, make_slot_reg(1, 0x1F, 0, 0));
    // Slave 24 (mem trace): pkt_id=2, arbiter=0, msel=0
    ss.configure_slave_slot(24, 0, make_slot_reg(2, 0x1F, 0, 0));

    // Master 7: packet mode, arbiter=0, msel_enable=0b0001 (accepts msel=0)
    ss.configure_master_packet(7, make_master_pkt_reg(0, 0b0001, false));

    // Build two 4-word packets (header + 3 data + TLAST on last).
    // Slave FIFO is 4 deep, so these fit. Master FIFO is only 2 deep,
    // so we drain between steps to simulate downstream consumption.
    let hdr1 = PacketHeader::new(1, 0, 2).with_type(PacketType::Trace);
    let hdr2 = PacketHeader::new(2, 0, 2).with_type(PacketType::Trace);

    // Packet 1 on slave 23
    ss.slaves[23].preload_with_tlast(hdr1.encode(), false);
    ss.slaves[23].preload_with_tlast(0xAAAA_0001, false);
    ss.slaves[23].preload_with_tlast(0xAAAA_0002, false);
    ss.slaves[23].preload_with_tlast(0xAAAA_0003, true);

    // Packet 2 on slave 24
    ss.slaves[24].preload_with_tlast(hdr2.encode(), false);
    ss.slaves[24].preload_with_tlast(0xBBBB_0001, false);
    ss.slaves[24].preload_with_tlast(0xBBBB_0002, false);
    ss.slaves[24].preload_with_tlast(0xBBBB_0003, true);

    // Step and drain the master each time (simulates downstream consumer)
    let mut output: Vec<u32> = Vec::new();
    for _ in 0..20 {
        tick(&mut ss);
        while let Some((word, _)) = ss.masters[7].pop_with_tlast() {
            output.push(word);
        }
    }

    // Should have all 8 words (2 x 4-word packets)
    assert_eq!(output.len(), 8, "expected 8 words, got {}: {:08X?}", output.len(), output);

    // First 4 words must ALL be from the same packet (no interleaving).
    // Slave 23 has lower index, so it gets priority.
    let first_pkt_id = output[0] & 0x1F;
    assert_eq!(first_pkt_id, 1, "slave 23 (lower index) should go first");

    // Words 1-3 of first packet: 0xAAAA_xxxx
    for i in 1..4 {
        assert_eq!(output[i] >> 16, 0xAAAA, "word {} should be from packet 1, got 0x{:08X}", i, output[i]);
    }

    // Second packet: words 4-7
    let second_pkt_id = output[4] & 0x1F;
    assert_eq!(second_pkt_id, 2, "packet 2 should follow");
    for i in 5..8 {
        assert_eq!(output[i] >> 16, 0xBBBB, "word {} should be from packet 2, got 0x{:08X}", i, output[i]);
    }
}

#[test]
fn test_different_arbiters_no_contention() {
    // Two slaves use DIFFERENT arbiters -- both proceed simultaneously.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Enable packet mode on trace slave ports
    ss.slaves[23].packet_enable = true;
    ss.slaves[24].packet_enable = true;
    // Slave 23: pkt_id=1, arbiter=0, msel=0
    ss.configure_slave_slot(23, 0, make_slot_reg(1, 0x1F, 0, 0));
    // Slave 24: pkt_id=2, arbiter=1, msel=0
    ss.configure_slave_slot(24, 0, make_slot_reg(2, 0x1F, 0, 1));

    // Master 7: arbiter=0, master 8: arbiter=1
    ss.configure_master_packet(7, make_master_pkt_reg(0, 0b0001, false));
    ss.configure_master_packet(8, make_master_pkt_reg(1, 0b0001, false));

    let hdr1 = PacketHeader::new(1, 0, 2).with_type(PacketType::Trace);
    let hdr2 = PacketHeader::new(2, 0, 2).with_type(PacketType::Trace);

    // 2-word packets (header + data+TLAST) fit within 2-deep master FIFO
    ss.slaves[23].preload_with_tlast(hdr1.encode(), false);
    ss.slaves[23].preload_with_tlast(0xAAAA_0001, true);

    ss.slaves[24].preload_with_tlast(hdr2.encode(), false);
    ss.slaves[24].preload_with_tlast(0xBBBB_0001, true);

    let held = |ss: &StreamSwitch| (ss.slaves[23].occupancy(), ss.slaves[24].occupancy());
    // Cycle 1: the packet stage holds both headers one cycle (`packet_stage_held`)
    tick(&mut ss);
    assert_eq!(held(&ss), (2, 2), "the packet stage holds every header one cycle");
    // Cycle 2: both headers cross in parallel (different arbiters)
    tick(&mut ss);
    assert_eq!(held(&ss), (1, 1), "both slaves should forward in parallel");
    // Cycle 3: both TLAST data words cross in parallel
    tick(&mut ss);
    assert_eq!(held(&ss), (0, 0), "both data words should forward in parallel");

    // Verify master 7 got packet 1, master 8 got packet 2
    let m7: Vec<u32> = ss.masters[7].words().map(|(w, _)| w).collect();
    let m8: Vec<u32> = ss.masters[8].words().map(|(w, _)| w).collect();

    assert_eq!(m7.len(), 2, "master 7 should have 2 words");
    assert_eq!(m8.len(), 2, "master 8 should have 2 words");
    assert_eq!(m7[0] & 0x1F, 1, "master 7 = packet 1");
    assert_eq!(m8[0] & 0x1F, 2, "master 8 = packet 2");
}

#[test]
fn test_arbiter_lock_released_on_tlast() {
    // Verify the arbiter is freed after TLAST so the next packet can proceed.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Enable packet mode on trace slave ports
    ss.slaves[23].packet_enable = true;
    ss.slaves[24].packet_enable = true;
    // Slave 23: arbiter=0
    ss.configure_slave_slot(23, 0, make_slot_reg(1, 0x1F, 0, 0));
    // Slave 24: arbiter=0 (same!)
    ss.configure_slave_slot(24, 0, make_slot_reg(2, 0x1F, 0, 0));
    // Master 7: arbiter=0
    ss.configure_master_packet(7, make_master_pkt_reg(0, 0b0001, false));

    // First packet: 2 words (header + data+TLAST) from slave 23
    let hdr1 = PacketHeader::new(1, 0, 2).with_type(PacketType::Trace);
    ss.slaves[23].preload_with_tlast(hdr1.encode(), false);
    ss.slaves[23].preload_with_tlast(0xAAAA_0001, true);

    // Cycle 1 holds the header at the packet stage, cycle 2 forwards it, cycle 3 the data + TLAST:
    // the arbiter is released.
    for _ in 0..3 {
        tick(&mut ss);
    }
    while ss.masters[7].has_data() {
        tick(&mut ss);
        ss.masters[7].pop();
    }

    // Arbiter should be free now
    assert!(ss.arbiter_locks[0].is_none(), "arbiter 0 should be free after TLAST");

    // Now slave 24 should be able to send through the same arbiter
    let hdr2 = PacketHeader::new(2, 0, 2).with_type(PacketType::Trace);
    ss.slaves[24].preload_with_tlast(hdr2.encode(), false);
    ss.slaves[24].preload_with_tlast(0xBBBB_0001, true);

    tick(&mut ss);
    assert_eq!(ss.slaves[24].occupancy(), 2, "slave 24's header is held at the packet stage");
    tick(&mut ss);
    assert_eq!(ss.slaves[24].occupancy(), 1, "slave 24 should now use arbiter 0");

    // Verify master 7 got packet 2's header
    let (w, _) = ss.masters[7].words().next().unwrap();
    assert_eq!(w & 0x1F, 2, "should be packet 2 header");
}

#[test]
fn test_cycle_active_tracks_port_activity() {
    // cycle_active captures whether a port had data at any point during
    // the routing cycle. This is needed for PORT_RUNNING trace events
    // because data enters and exits FIFOs within a single route_streams()
    // call, making between-step has_data() checks always see empty ports.
    let mut port = StreamPort::new(0, PortDirection::Slave, PortType::Dma(0));

    // Initially not active
    assert!(!port.cycle_active);
    assert!(!port.has_data());

    // Push marks active
    port.push_with_tlast(0xAAAA, false);
    assert!(port.cycle_active);

    // Pop drains data, but cycle_active persists
    settle(&mut port);
    port.pop();
    assert!(!port.has_data(), "FIFO should be empty after pop");
    assert!(port.cycle_active, "cycle_active should persist after pop");
}

#[test]
fn test_cycle_beat_tracks_actual_beat_crossings() {
    // cycle_beat is the HW-faithful PORT_RUNNING signal: it is set only when a
    // beat crosses the port's ONE external AXI interface this cycle, and --
    // unlike cycle_active -- it is NOT seeded from has_data() at
    // begin_routing_cycle. This distinguishes "running" (external beat) from
    // "idle-with-buffered-data" (a port holding residual FIFO data). A master
    // port (here the S2MM-feeding side) watches its OUTPUT, so its external beat
    // is the pop; the crossbar push that fills it is internal. (The slave-side
    // push semantics are covered by
    // slave_port_beats_on_external_push_not_internal_pop.)
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));
    assert!(!port.cycle_beat);

    // The crossbar fills a master internally -- not an external handshake.
    port.push_with_tlast(0x1111, false);
    assert!(!port.cycle_beat, "master push (internal crossbar fill) must NOT set cycle_beat");

    // The master drives its downstream consumer -- external output handshake.
    settle(&mut port);
    port.pop();
    assert!(port.cycle_beat, "master pop (external output handshake) sets cycle_beat");
}

#[test]
fn test_begin_routing_cycle_does_not_seed_beat_from_fifo() {
    // The crux of the receive-port fix: a port that merely HOLDS buffered data
    // (no beat this cycle) must NOT be marked running. begin_routing_cycle
    // seeds cycle_active from has_data() (for clock gating) but leaves
    // cycle_beat false, so PORT_RUNNING only asserts on real beat crossings.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.slaves[1].push_with_tlast(0x1234, false);

    ss.begin_routing_cycle();

    assert!(ss.slaves[1].cycle_active, "buffered-data port stays active (clock gating)");
    assert!(!ss.slaves[1].cycle_beat, "buffered-data port without a beat this cycle must NOT be running");
}

#[test]
fn test_begin_routing_cycle_seeds_from_fifo() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Put data in slave[1] (simulating backpressure holdover)
    ss.slaves[1].push_with_tlast(0x1234, false);

    // begin_routing_cycle seeds cycle_active from existing FIFO state
    ss.begin_routing_cycle();

    assert!(ss.slaves[1].cycle_active, "slave with existing data should be active");
    assert!(!ss.slaves[0].cycle_active, "empty slave should not be active");
    assert!(!ss.masters[0].cycle_active, "empty master should not be active");
}

#[test]
fn test_begin_routing_cycle_clears_previous() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Push data to mark a port active
    ss.slaves[0].push_with_tlast(0xAAAA, false);
    assert!(ss.slaves[0].cycle_active);

    // Drain it
    settle(&mut ss.slaves[0]);
    ss.slaves[0].pop();

    // begin_routing_cycle clears the stale active flag
    ss.begin_routing_cycle();
    assert!(!ss.slaves[0].cycle_active, "empty port should not be active after begin_routing_cycle");
}

#[test]
fn test_cycle_tlast_tracks_tlast_on_push() {
    let mut port = StreamPort::new(0, PortDirection::Master, PortType::Dma(0));

    // Push without TLAST: cycle_tlast stays false
    port.push_with_tlast(0x1111, false);
    assert!(!port.cycle_tlast);

    // Push with TLAST: cycle_tlast becomes true
    port.begin_cycle();
    port.push_with_tlast(0x2222, true);
    assert!(port.cycle_tlast);
}

#[test]
fn test_cycle_tlast_tracks_tlast_on_pop() {
    let mut port = StreamPort::new(0, PortDirection::Slave, PortType::Dma(0));

    // Push a word with TLAST (cycle_tlast set on push)
    port.push_with_tlast(0xAAAA, true);
    assert!(port.cycle_tlast);

    // Reset to test pop path (begin_cycle clears cycle_tlast)
    settle(&mut port);
    assert!(!port.cycle_tlast);
    let (_, tlast) = port.pop_with_tlast().unwrap();
    assert!(tlast);
    assert!(port.cycle_tlast, "pop_with_tlast should set cycle_tlast");
}

#[test]
fn test_begin_routing_cycle_clears_stalled_and_tlast() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    // Manually set flags to verify they get cleared
    ss.slaves[0].cycle_stalled = true;
    ss.slaves[0].cycle_tlast = true;
    ss.masters[0].cycle_stalled = true;
    ss.masters[0].cycle_tlast = true;

    ss.begin_routing_cycle();

    assert!(!ss.slaves[0].cycle_stalled);
    assert!(!ss.slaves[0].cycle_tlast);
    assert!(!ss.masters[0].cycle_stalled);
    assert!(!ss.masters[0].cycle_tlast);
}

// ========================================================================
// Packet routing integration tests (MemTile-focused)
// ========================================================================

#[test]
fn test_packet_routing_basic_memtile() {
    // MemTile DMA slave[0] routes pkt_id=0 to North master[12].
    // Verifies the fundamental packet path: header match -> arbiter -> master.
    let mut ss = StreamSwitch::new_mem_tile(0, 1);

    // Enable packet mode on slave[0] (bit 31=enable, bit 30=packet_enable)
    ss.slaves[0].packet_enable = true;
    // Slave[0] (DMA:0): pkt_id=0, mask=0x1F, arbiter=0, msel=0
    ss.configure_slave_slot(0, 0, make_slot_reg(0, 0x1F, 0, 0));
    // Master[12] (North:1): packet mode, arbiter=0, msel_enable=0b0001
    ss.configure_master_packet(12, make_master_pkt_reg(0, 0b0001, false));

    // Build a 4-word packet: header + 2 data + data+TLAST
    let hdr = PacketHeader::new(0, 0, 1).encode();
    ss.slaves[0].preload_with_tlast(hdr, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0001, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0002, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0003, true);

    // Step and drain master each time (FIFO capacity is 2)
    let mut output = Vec::new();
    for _ in 0..8 {
        tick(&mut ss);
        while let Some((w, _)) = ss.masters[12].pop_with_tlast() {
            output.push(w);
        }
    }

    assert_eq!(output.len(), 4, "master[12] should have 4 words: {:08X?}", output);
    assert_eq!(output[0], hdr, "first word should be the header");
    assert_eq!(output[1], 0xDA7A_0001);
    assert_eq!(output[2], 0xDA7A_0002);
    assert_eq!(output[3], 0xDA7A_0003);

    // No other master should have data (spot-check DMA and South masters)
    for m in [0, 1, 7, 8, 9, 10, 11, 13] {
        assert!(!ss.masters[m].has_data(), "master[{}] should be empty but has data", m);
    }
}

#[test]
fn test_packet_routing_multi_slave_memtile() {
    // Two MemTile slaves with different pkt_ids route to different masters.
    // slave[0] (DMA:0) pkt_id=0 -> master[9] (South:2)
    // slave[13] (North:0) pkt_id=1 -> master[0] (DMA:0)
    let mut ss = StreamSwitch::new_mem_tile(0, 1);

    // Enable packet mode on both slaves
    ss.slaves[0].packet_enable = true;
    ss.slaves[13].packet_enable = true;
    // Slave[0]: pkt_id=0, arbiter=0, msel=0
    ss.configure_slave_slot(0, 0, make_slot_reg(0, 0x1F, 0, 0));
    // Slave[13]: pkt_id=1, arbiter=1, msel=0
    ss.configure_slave_slot(13, 0, make_slot_reg(1, 0x1F, 0, 1));

    // Master[9] (South:2): arbiter=0, msel_enable=0b0001
    ss.configure_master_packet(9, make_master_pkt_reg(0, 0b0001, false));
    // Master[0] (DMA:0): arbiter=1, msel_enable=0b0001
    ss.configure_master_packet(0, make_master_pkt_reg(1, 0b0001, false));

    // Packet from DMA slave (pkt_id=0): 2 words
    let hdr0 = PacketHeader::new(0, 0, 1).encode();
    ss.slaves[0].preload_with_tlast(hdr0, false);
    ss.slaves[0].preload_with_tlast(0xAAAA_0001, true);

    // Packet from North slave (pkt_id=1): 2 words
    let hdr1 = PacketHeader::new(1, 0, 2).encode();
    ss.slaves[13].preload_with_tlast(hdr1, false);
    ss.slaves[13].preload_with_tlast(0xBBBB_0001, true);

    // Step enough times
    for _ in 0..4 {
        tick(&mut ss);
    }

    // Master[9] should have pkt_id=0 data
    let (w, _) = ss.masters[9].pop_with_tlast().unwrap();
    assert_eq!(w & 0x1F, 0, "master[9] should have pkt_id=0");

    // Master[0] should have pkt_id=1 data
    let (w, _) = ss.masters[0].pop_with_tlast().unwrap();
    assert_eq!(w & 0x1F, 1, "master[0] should have pkt_id=1");
}

#[test]
fn test_packet_routing_drop_header() {
    // When drop_header=true, the header word is consumed from the slave
    // but NOT forwarded to the master. Only data words appear in output.
    let mut ss = StreamSwitch::new_mem_tile(0, 1);

    // Enable packet mode on slave[0]
    ss.slaves[0].packet_enable = true;
    // Slave[0]: pkt_id=0, arbiter=0, msel=0
    ss.configure_slave_slot(0, 0, make_slot_reg(0, 0x1F, 0, 0));
    // Master[0]: arbiter=0, msel_enable=0b0001, drop_header=TRUE
    ss.configure_master_packet(0, make_master_pkt_reg(0, 0b0001, true));

    // 3-word packet: header + data + data+TLAST
    let hdr = PacketHeader::new(0, 0, 1).encode();
    ss.slaves[0].preload_with_tlast(hdr, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0001, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0002, true);

    for _ in 0..4 {
        tick(&mut ss);
    }

    // Master should have only the 2 data words (header dropped)
    let output: Vec<u32> = ss.masters[0].words().map(|(w, _)| w).collect();
    assert_eq!(output.len(), 2, "drop_header should remove header, leaving 2 data words: {:08X?}", output);
    assert_eq!(output[0], 0xDA7A_0001);
    assert_eq!(output[1], 0xDA7A_0002);

    // Slave should be empty (header was consumed, not left behind)
    assert!(!ss.slaves[0].has_data(), "slave should be drained");
}

#[test]
fn test_packet_routing_no_route_is_fatal() {
    // A packet with no matching route should produce a fatal error.
    let mut ss = StreamSwitch::new_mem_tile(0, 1);

    // Enable packet mode on slave[0]
    ss.slaves[0].packet_enable = true;
    // Configure slave[0] for pkt_id=0 only
    ss.configure_slave_slot(0, 0, make_slot_reg(0, 0x1F, 0, 0));
    ss.configure_master_packet(9, make_master_pkt_reg(0, 0b0001, false));

    // Push a packet with pkt_id=1 (unmatched)
    let hdr = PacketHeader::new(1, 0, 1).encode();
    ss.slaves[0].preload_with_tlast(hdr, false);
    ss.slaves[0].preload_with_tlast(0xDA7A_0001, true);

    tick(&mut ss);

    // Should produce a fatal error
    assert!(!ss.fatal_errors.is_empty(), "unroutable packet should produce fatal error");
    assert!(
        ss.fatal_errors[0].contains("no packet route"),
        "error should mention 'no packet route': {}",
        ss.fatal_errors[0]
    );
}

/// Build an N-word multicast test packet: header + (N-2) data + TLAST data word.
fn build_multicast_pkt(stream_id: u8, n: usize) -> Vec<(u32, bool)> {
    let hdr = PacketHeader::new(stream_id, 0, 2).with_type(PacketType::Trace);
    let mut words = Vec::with_capacity(n);
    words.push((hdr.encode(), false));
    for i in 0..(n - 2) {
        words.push((0xAAAA_0000 | (i as u32), false));
    }
    words.push((0xAAAA_FFFF, true));
    words
}

#[test]
fn test_multicast_slow_path_does_not_block_fast_path() {
    // One slave multicasts a packet to two masters on the same arbiter+msel.
    // The downstream of one master (M_B = port 8) is never drained during
    // phase 1; M_A (port 7) is drained every step. Under the old all-or-
    // nothing rule, the slave would stall once M_B's FIFO filled and M_A
    // would also stop receiving. Under per-target backpressure, the slave
    // keeps pushing into M_A's pending queue independently.
    //
    // Unit-level analog of the packet_flow_fanout multicast deadlock in
    // findings/2026-05-11-emu-trace-widened-distributed-routing.md.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    ss.slaves[23].packet_enable = true;
    ss.configure_slave_slot(23, 0, make_slot_reg(1, 0x1F, 0, 0));
    ss.configure_master_packet(7, make_master_pkt_reg(0, 0b0001, false));
    ss.configure_master_packet(8, make_master_pkt_reg(0, 0b0001, false));

    // 12-word packet -- longer than the slave FIFO (depth 4), so we refill
    // from a virtual upstream each cycle.
    let mut feed = build_multicast_pkt(1, 12).into_iter().peekable();

    let mut a_drained: Vec<u32> = Vec::new();
    for _ in 0..60 {
        while let Some(&(d, t)) = feed.peek() {
            if !ss.slaves[23].push_with_tlast(d, t) {
                break;
            }
            feed.next();
        }
        tick(&mut ss);
        while let Some((w, _)) = ss.masters[7].pop_with_tlast() {
            a_drained.push(w);
        }
    }

    assert_eq!(
        a_drained.len(),
        12,
        "fast multicast target should receive full packet despite blocked sibling: got {}: {:08X?}",
        a_drained.len(),
        a_drained,
    );
    assert!(ss.arbiter_locks[0].is_some(), "arbiter should still be held while M_B's pending is undrained");

    // Phase 2: drain M_B and watch the packet complete.
    let mut b_drained: Vec<u32> = Vec::new();
    for _ in 0..60 {
        tick(&mut ss);
        while let Some((w, _)) = ss.masters[8].pop_with_tlast() {
            b_drained.push(w);
        }
    }

    assert_eq!(b_drained.len(), 12, "slow target should eventually receive full packet");
    assert!(ss.arbiter_locks[0].is_none(), "arbiter should release once both targets have drained TLAST");
}

#[test]
fn test_multicast_reconverging_arbiter_no_deadlock() {
    // Same multicast topology, but drain M_A every cycle and M_B every
    // fourth cycle -- simulating M_B losing arbitration on a downstream
    // tile (the packet_flow_fanout pattern). Both masters must eventually
    // receive every word.
    let mut ss = StreamSwitch::new_compute_tile(0, 2);

    ss.slaves[23].packet_enable = true;
    ss.configure_slave_slot(23, 0, make_slot_reg(1, 0x1F, 0, 0));
    ss.configure_master_packet(7, make_master_pkt_reg(0, 0b0001, false));
    ss.configure_master_packet(8, make_master_pkt_reg(0, 0b0001, false));

    let mut feed = build_multicast_pkt(1, 10).into_iter().peekable();
    let mut a_out: Vec<u32> = Vec::new();
    let mut b_out: Vec<u32> = Vec::new();

    for cyc in 0..120 {
        while let Some(&(d, t)) = feed.peek() {
            if !ss.slaves[23].push_with_tlast(d, t) {
                break;
            }
            feed.next();
        }
        tick(&mut ss);
        while let Some((w, _)) = ss.masters[7].pop_with_tlast() {
            a_out.push(w);
        }
        if cyc % 4 == 3 {
            while let Some((w, _)) = ss.masters[8].pop_with_tlast() {
                b_out.push(w);
            }
        }
    }
    for _ in 0..40 {
        tick(&mut ss);
        while let Some((w, _)) = ss.masters[8].pop_with_tlast() {
            b_out.push(w);
        }
    }

    assert_eq!(a_out.len(), 10, "M_A received {} words: {:08X?}", a_out.len(), a_out);
    assert_eq!(b_out.len(), 10, "M_B received {} words: {:08X?}", b_out.len(), b_out);
    assert!(ss.arbiter_locks[0].is_none(), "arbiter released after packet completes");
}

/// The stream switch's FIFO (AM020 ch.2:74: one FIFO, 16 deep, TLAST kept) joins master port
/// FIFO:0 to slave port FIFO:0: what a route delivers to the master comes out of the slave, in
/// order, `fifo_depth` words held. Routing a flow `Core -> FIFO:0` and `FIFO:0 -> Core` through
/// it wedged the emulator because nothing ever carried a word from the master to the slave.
#[test]
fn the_switch_fifo_carries_master_fifo_words_to_the_slave_fifo_in_order() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    let fifo_master = ss.masters.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    let fifo_slave = ss.slaves.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    ss.configure_local_route(0, fifo_master); // Core slave -> FIFO master
    ss.configure_local_route(fifo_slave, 0); // FIFO slave -> Core master

    // keep the Core master drained and feed the Core slave: a word crosses both hops
    let mut got = Vec::new();
    let mut next = 0u32;
    for cycle in 0..200 {
        if next < 40 && ss.slaves[0].can_accept() {
            ss.slaves[0].push_with_tlast(0x7000 + next, next == 39);
            next += 1;
        }
        tick(&mut ss);
        if let Some((w, t)) = ss.masters[0].pop_with_tlast() {
            got.push((w, t));
        }
        let _ = cycle;
    }
    let want: Vec<(u32, bool)> = (0..40).map(|i| (0x7000 + i, i == 39)).collect();
    assert_eq!(got, want, "all words, in order, TLAST kept");
}

#[test]
fn the_switch_fifo_holds_its_depth_when_the_slave_side_is_blocked() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    let fifo_master = ss.masters.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    let fifo_slave = ss.slaves.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    ss.configure_local_route(0, fifo_master);
    ss.configure_local_route(fifo_slave, 0);
    // the Core master is never drained: the path fills up and stops
    let mut accepted = 0;
    for _ in 0..400 {
        if ss.slaves[0].push(accepted) {
            accepted += 1;
        }
        tick(&mut ss);
    }
    let depth = xdna_archspec::aie2::timing::STREAM_SWITCH_FIFO_DEPTH as usize;
    assert_eq!(depth, 16);
    let held = ss.masters[fifo_master].occupancy();
    assert_eq!(held, depth, "the FIFO filled to its depth");
    // everything accepted is somewhere in the path: nothing lost
    let in_path = ss.slaves.iter().map(|p| p.occupancy()).sum::<usize>()
        + ss.masters.iter().map(|p| p.occupancy()).sum::<usize>()
        + ss.fifo_out_regs.iter().flatten().count();
    assert_eq!(in_path as u32, accepted);
}

// ========================================================================
// Crossing buffering = slave FIFO + master FIFO (AM020 ch.2:84-92, NPU1 silicon)
// ========================================================================

/// Push one word per cycle into `slave` until it refuses, never draining `master`, and return
/// how many words the crossing took.
fn fill_blocked_crossing(ss: &mut StreamSwitch, slave: usize) -> usize {
    let mut accepted = 0;
    for _ in 0..64 {
        if ss.slaves[slave].push(accepted as u32) {
            accepted += 1;
        }
        tick(ss);
    }
    accepted
}

/// An external -> external crossing holds exactly its two FIFOs: slave 4 + external master 4 = 8
/// (AM020 ch.2:92 "4-cycle latency and 8-deep FIFO"). Silicon pins the same number: a stalled
/// consumer one more tile away absorbs 8 more words (R4-D3 egress race, core and DMA sources,
/// 48/56/64/72), so the 4-cycle traversal latency adds no storage of its own.
#[test]
fn external_crossing_holds_its_slave_and_master_fifos_and_no_more() {
    use xdna_archspec::aie2::stream_switch::compute;
    let mut ss = StreamSwitch::new_compute_tile(0, 3);
    let slave = compute::SOUTH_SLAVE_START as usize;
    let master = compute::NORTH_MASTER_START as usize;
    ss.configure_local_route(slave, master);
    let accepted = fill_blocked_crossing(&mut ss, slave);
    assert_eq!(accepted, 8, "ext->ext crossing must hold slave 4 + master 4");
    assert_eq!(ss.masters[master].occupancy(), 4, "the master FIFO is full");
}

/// A local -> local crossing holds slave 4 + local master 2 = 6 (AM020 ch.2:86).
#[test]
fn local_crossing_holds_its_slave_and_master_fifos_and_no_more() {
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    ss.configure_local_route(0, 0);
    assert_eq!(fill_blocked_crossing(&mut ss, 0), 6, "local->local crossing must hold 4 + 2");
}

/// Counting the traversal latency against the FIFOs must not throttle a draining crossing: with
/// the master popped every cycle the slave takes a word every cycle and the master delivers one
/// every cycle after the latency.
#[test]
fn a_draining_crossing_moves_one_word_per_cycle() {
    use xdna_archspec::aie2::stream_switch::compute;
    for (slave, master, drain_core) in [
        (0usize, 0usize, true),
        (compute::SOUTH_SLAVE_START as usize, compute::NORTH_MASTER_START as usize, false),
    ] {
        let mut ss = StreamSwitch::new_compute_tile(0, 3);
        ss.configure_local_route(slave, master);
        let latency = ss.slaves[slave].stage_count() + ss.masters[master].stage_count();
        let mut refused = 0;
        let mut delivered = Vec::new();
        for c in 0..100u32 {
            if !ss.slaves[slave].push(c) {
                refused += 1;
            }
            tick(&mut ss);
            if let Some(w) = ss.masters[master].pop() {
                delivered.push(w);
            }
        }
        assert_eq!(refused, 0, "slave refused a word (core master: {drain_core})");
        // word c enters in cycle c and may leave in cycle c + latency; the pops run in cycles 1..=100
        assert_eq!(delivered.len(), 101 - latency, "one word per cycle after the latency");
        assert!(delivered.iter().enumerate().all(|(i, &w)| w == i as u32), "in order");
    }
}

/// A flow through the switch FIFO holds 21 words more than the same flow around it, on silicon
/// (core source 47 vs 26, DMA source 68 vs 48 with the staging's granule phase; R4-D3 data race):
/// the FIFO's 16, the FIFO slave port's 4, and the one register that hands a word from the FIFO
/// to its slave port (the cycle the FIFO route's latency adds; round trip +4 on silicon,
/// `gen_stream_rtt_probe.py`).
#[test]
fn the_switch_fifo_route_holds_21_words_more_than_the_direct_route() {
    let direct = {
        let mut ss = StreamSwitch::new_compute_tile(0, 2);
        ss.configure_local_route(0, 0);
        fill_blocked_crossing(&mut ss, 0)
    };
    let mut ss = StreamSwitch::new_compute_tile(0, 2);
    let fifo_master = ss.masters.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    let fifo_slave = ss.slaves.iter().position(|p| p.port_type == PortType::Fifo).unwrap();
    ss.configure_local_route(0, fifo_master);
    ss.configure_local_route(fifo_slave, 0);
    let mut accepted = 0u32;
    for _ in 0..400 {
        if ss.slaves[0].push(accepted) {
            accepted += 1;
        }
        tick(&mut ss);
    }
    assert_eq!(direct, 6);
    assert_eq!(accepted as usize, direct + 21);
}
