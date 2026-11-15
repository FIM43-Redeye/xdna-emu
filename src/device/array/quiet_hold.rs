//! A quiet switch's hold: the first word to cross one of its ports waits one cycle.
//!
//! Silicon (NPU1, 2026-11-13/14: crossing-wake probes, the slack twins, depth probes, sw, mr / mq,
//! the parked-drain bridge rows, the stage-separation probe): every compute or memtile stream
//! switch whose adaptive clock gate is engaged (no word crossed any of its ports, in either
//! direction, for its abort period) holds for one cycle the first word that would cross one of its
//! ports, and wakes. The hold is a rule at that port boundary of the stage model and nothing else:
//!
//! - a word entering one of its slaves (from the tile's MM2S, core, trace unit or control-response
//!   queue, or over a wire from a neighbour) stays where it is one cycle;
//! - a word leaving one of its masters (onto a wire, or into its S2MM, core or control unit)
//!   stays in the master one cycle.
//!
//! Everything the source and the sink see follows from the register slices (`StreamPort`):
//! a hold k hops out stalls the source port at its stream's slot 8k (the back-pressure travels a
//! stage a cycle over 4k stages of 2 words), later by every stall before it, and a cycle on which
//! the source had nothing to send absorbs it; a parked path drained from its far end shows a
//! one-cycle gap at the sink's slot 8k for a quiet switch k hops up, because a full chain of
//! slices drains in lockstep. Silicon: + 8 / + 16 / + 24 for k = 1 / 2 / 3 (slack, crossing arm b),
//! the 2-hop circuit's source master r8 g1 r24 and hop master r32 (stage-separation probe), the
//! shim S2MM's starvation at START_TASK + 14 / + 23 (parked drains), the memtile-fed lock probe's
//! gap 8 words into the restart.
//!
//! A shim switch never holds a word crossing from a neighbour or its trace unit, or leaving
//! (silicon, the no-data trace probe: trace packets and words entering from North and West reach
//! the shim S2MM at the same delay after thousands of quiet cycles as after none). The one entry
//! it holds is its own DMA MM2S's word (through the mux), UNMEASURED and kept from the earlier
//! model.

use super::TileArray;
use crate::device::tile::TileKind;

/// The port boundary of a switch a word is about to cross.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Crossing {
    /// Into the switch's slave port of this index.
    Into(usize),
    /// Out of the switch's master port of this index.
    OutOf,
}

impl TileArray {
    /// Whether a switch takes part in the hold for every crossing: compute and memtile switches.
    pub(super) fn holds_first_words(&self, idx: usize) -> bool {
        matches!(self.tiles[idx].tile_kind, TileKind::Compute | TileKind::Mem)
    }

    /// Whether `idx`'s switch, quiet at the start of this cycle, holds a word that would cross
    /// `crossing` this cycle. The caller decides the crossing would otherwise happen, and records the
    /// hold (`note_hold`).
    pub(super) fn holds_crossing(&self, idx: usize, crossing: Crossing) -> bool {
        let t = &self.tiles[idx];
        if !self.clock.is_adaptive_ss_engaged(t.col, t.row) {
            return false;
        }
        match t.tile_kind {
            TileKind::Compute | TileKind::Mem => true,
            TileKind::ShimNoc | TileKind::ShimPl => match crossing {
                Crossing::Into(slave) => t.shim_mux_mm2s_slaves.iter().flatten().any(|&s| s == slave),
                Crossing::OutOf => false,
            },
        }
    }

    /// Record a hold by `idx`'s switch: it wakes (its idle detector sees activity this cycle).
    pub(super) fn note_hold(&mut self, idx: usize) {
        self.ss_woken_by_hold[idx] = true;
    }
}
