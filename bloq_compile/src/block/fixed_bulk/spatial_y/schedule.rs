//! One five-slot clock for a moving spatial Y seam. In the east-facing
//! frame h = 0, 1 are the two arm columns. Rows y >= k have joined.
//! All four-corner words list zero-based slots in NW, NE, SW, SE order.
use super::geometry::Face;
use crate::signature::Connectivity;
use bloq_graph::{Basis, Direction};
use glam::IVec2;
use smallvec::{SmallVec, smallvec};

use super::super::mixed_seam::{Extraction, LINK, flagged_links};

pub(super) struct WallSchedule {
    /// North and south data slots, indexed by arm.
    pub data: [[usize; 2]; 2],
    /// Slot, control and target of each link CNOT.
    pub links: SmallVec<[(usize, usize, usize); 4]>,
}

/// Slot numbers at NW, NE, SW and SE. A half-turn reverses the word.
pub(super) type Word = [usize; 4];

pub(super) fn corner(delta: IVec2) -> usize {
    2 * usize::from(delta.y < 0) + usize::from(delta.x > 0)
}

const X: Word = [0, 3, 2, 4];
const Z: Word = [0, 1, 2, 4];

/// The mirrored part of the host shrinks by two rows every other round.
fn host(d: i32, k: i32, h: i32, y: i32) -> Word {
    let top = mirrored_rows(d, k);
    if top > 0 {
        if (1..=top).contains(&y) {
            match (h, y % 2) {
                (-2, 0) => return [0, 1, 2, 3],
                (-2, _) => return [0, 2, 1, 4],
                (-1, 0) => return [2, 0, 4, 1],
                (-1, _) => return [1, 0, 3, 2],
                _ => {}
            }
        }
        if h == -1 && y == top + 1 {
            return [0, 1, 3, 4];
        }
    }
    if (h + y) % 2 == 0 { Z } else { X }
}

/// Unpadded host columns -1 and -2 at the join with the reversed sweep.
fn unpadded(d: i32, k: i32, h: i32, y: i32) -> Word {
    debug_assert!(matches!(h, -2 | -1));
    let z = (h + y) % 2 == 0;
    if h == -1 && y == d {
        return if (3..d).contains(&k) { [0, 1, 3, 4] } else { Z };
    }
    if (3..d).contains(&k) && y <= ((k - 1) & !1) + 1 {
        return match h {
            -1 => host(d, k, h, y),
            -2 if !z => [0, 2, 1, 4],
            _ => [0, 1, 2, 3],
        };
    }
    if h == -1 && k < d && y > 1 && y < d - 1 {
        return if z { Z } else { [0, 3, 1, 4] };
    }
    if z { [0, 1, 2, 3] } else { [0, 2, 1, 3] }
}

#[derive(Clone, Copy)]
struct Sweep {
    index: usize,
    rows: bool,
    z: bool,
    order: Word,
}

impl Sweep {
    fn new(d: i32, k: i32, h: i32, y: i32) -> Self {
        let z = (h + y) % 2 == 0;
        // Across the front X hooks change direction together. Below
        // it, the diagonal to the far corner divides the Z hooks.
        let rows = if h < 2 {
            z || (k < d && y < k - 1)
        } else if y >= k {
            !z
        } else {
            z && h + y <= d
        };
        let east_first = if k == d {
            h >= 1
        } else if k <= 2 {
            false
        } else if h == 0 {
            y <= ((k - 1) & !1)
        } else {
            k % 2 == 1 && if h <= 2 { y == k - 1 } else { y <= k }
        };
        let order = if rows { [0, 1, 2, 3] } else { [0, 2, 1, 3] };
        Self {
            index: (h * (d + 1) + y) as usize,
            rows,
            z,
            order: order.map(|i| i ^ usize::from(east_first)),
        }
    }

    // Equal-rank visits occupy both possible slots. Stacked checks
    // prefer the lower one, side-by-side checks prefer rows then Z,
    // and diagonal neighbors prefer the column sweep.
    fn first(&self, other: &Self, rank: usize) -> bool {
        let i = self.order[rank];
        let j = other.order[rank];
        match i ^ j {
            2 => i < j,
            1 if self.rows != other.rows => self.rows,
            1 => self.z,
            3 => !self.rows,
            _ => unreachable!("two checks cannot share a corner in the same direction"),
        }
    }
}

/// A check's SW site has the same index as the previous check row.
/// The first data column is the last column of the host.
fn site(index: usize, corner: usize, stride: usize) -> usize {
    index + (corner % 2) * stride - corner / 2
}

fn wall_data(y: i32) -> [[usize; 2]; 2] {
    if y % 2 == 0 {
        [[1, 2], [2, 3]]
    } else {
        [[0, 2], [2, 4]]
    }
}

pub(super) struct Front {
    stride: usize,
    slots: Vec<Word>,
}

impl Front {
    pub(super) fn new(d: i32, k: i32, width: i32) -> Self {
        // A narrower patch is cut from the distance-d schedule before
        // the final padding pass. Keep the west contacts of outer Z checks.
        let extent = d.max(width);
        let stride = (d + 1) as usize;
        let size = stride * (extent as usize + 1);
        let slots = vec![[0; 4]; size];
        let mut busy = vec![0u8; size];

        let mut front = Self { stride, slots };
        front.reserve_edges(d, k, extent, &mut busy);
        let mut sweeps = Vec::new();
        for h in 0..extent {
            let top = if h < 2 { k } else { d };
            sweeps.extend((1..top).map(|y| Sweep::new(d, k, h, y)));
        }
        front.pack(&sweeps, &mut busy);
        if width < d {
            let cut = width as usize * stride;
            sweeps.retain(|s| s.index < cut);
            // The new outer boundary drops the X checks. Free their
            // two west contacts before delaying the remaining visits.
            for y in 1..=d {
                if (width + y) % 2 != 0 {
                    let index = cut + y as usize;
                    if y < d {
                        busy[site(index, 0, stride)] &= !(1 << front.slots[index][0]);
                    }
                    busy[site(index, 2, stride)] &= !(1 << front.slots[index][2]);
                }
            }
        }
        front.pad(&sweeps, &mut busy);
        front
    }

    fn reserve_edges(&mut self, d: i32, k: i32, extent: i32, busy: &mut [u8]) {
        let stride = self.stride;
        // Reserve the host, wall arms and shortened boundary checks.
        // Link CNOTs touch retired sites only, outside the CSS sweeps.
        for y in 1..=d {
            let [_, ne, _, se] = host(d, k, -1, y);
            if y < d {
                busy[y as usize] |= 1 << ne;
            }
            busy[y as usize - 1] |= 1 << se;
        }
        for y in k..d {
            for (arm, [north, south]) in wall_data(y).into_iter().enumerate() {
                let q = 2 * arm * stride + y as usize;
                busy[q] |= 1 << north;
                busy[q - 1] |= 1 << south;
            }
        }
        let mut reserve = |h: i32, y: i32, i: usize, slot: usize| {
            let index = h as usize * stride + y as usize;
            self.slots[index][i] = slot;
            busy[site(index, i, stride)] |= 1 << slot;
        };
        for h in (0..=extent).step_by(2) {
            let [nw, ne] = bottom(d, k, h);
            reserve(h, 0, 0, nw);
            if h < extent {
                reserve(h, 0, 1, ne);
                if h > 0 {
                    reserve(h, d, 2, if k == d { 4 } else { 3 });
                    reserve(h, d, 3, if k == d { 2 } else { 4 });
                }
            }
        }
        for y in 1..d {
            if (extent + y) % 2 == 0 {
                let [nw, sw] = outer(d, k, y);
                reserve(extent, y, 0, nw);
                reserve(extent, y, 2, sw);
            }
        }
    }

    fn pack(&mut self, sweeps: &[Sweep], busy: &mut [u8]) {
        let stride = self.stride;
        // A four-site check has one idle slot. Its r-th visit can
        // only occupy r or r+1, so unequal ranks never cross.
        let mut first = vec![None; busy.len()];
        for rank in 0..4 {
            first.fill(None);
            for s in sweeps {
                let q = site(s.index, s.order[rank], stride);
                if first[q].is_none_or(|other| s.first(other, rank)) {
                    first[q] = Some(s);
                }
            }
            for s in sweeps {
                let i = s.order[rank];
                let q = site(s.index, i, stride);
                let word = &mut self.slots[s.index];
                let late = first[q].expect("ranked visit").index != s.index
                    || (rank > 0 && word[s.order[rank - 1]] == rank)
                    || busy[q] & (1 << rank) != 0;
                let slot = rank + usize::from(late);
                debug_assert_eq!(busy[q] & (1 << slot), 0);
                busy[q] |= 1 << slot;
                word[i] = slot;
            }
        }
    }

    fn pad(&mut self, sweeps: &[Sweep], busy: &mut [u8]) {
        let stride = self.stride;
        // Slide visits into the next slot only when both ends are idle.
        // Horizontal hooks move just the final visit.
        for slot in (1..=3).rev() {
            for s in sweeps {
                let word = &mut self.slots[s.index];
                if (slot < 3 && s.rows) || word.contains(&(slot + 1)) {
                    continue;
                }
                let Some(i) = word.iter().position(|&v| v == slot) else {
                    continue;
                };
                let q = site(s.index, i, stride);
                if busy[q] & (1 << (slot + 1)) == 0 {
                    busy[q] ^= 3 << slot;
                    word[i] += 1;
                }
            }
        }
    }

    pub(super) fn css(&self, h: i32, y: i32) -> Word {
        self.slots[h as usize * self.stride + y as usize]
    }
}

pub(super) fn wall(y: i32, kind: Extraction) -> WallSchedule {
    debug_assert_eq!(y % 2 == 0, kind == Extraction::FlaggedCat);
    let links = match kind {
        Extraction::FlaggedCat => SmallVec::from_buf(flagged_links(0)),
        Extraction::ParityMeter => smallvec![(3, 0, LINK), (0, 1, LINK)],
    };
    WallSchedule {
        data: wall_data(y),
        links,
    }
}

fn bottom(d: i32, k: i32, h: i32) -> [usize; 2] {
    if k == d {
        return if h == 0 { [0, 1] } else { [1, 0] };
    }
    if k <= 2 {
        return if h == 0 { [0, 1] } else { [0, 2] };
    }
    match h {
        0 => [1, 0],
        2 => [0, 1],
        _ if k % 2 == 0 => [0, 2],
        _ => [4, 2],
    }
}

fn outer(d: i32, k: i32, y: i32) -> [usize; 2] {
    if k == d {
        [3, 4]
    } else if k <= 2 || y > k {
        [0, 1]
    } else if k % 2 == 0 {
        if y == k - 1 { [1, 0] } else { [0, 1] }
    } else if y == k {
        [1, 4]
    } else {
        [2, 3]
    }
}

/// A connected chain only changes how the host meets the cap. All
/// extensions use exactly the same moving front and wall timing.
#[derive(Clone, Copy)]
pub(super) enum HostClock {
    Single,
    Opposed,
    Junction(Rim),
}

impl HostClock {
    pub(super) fn slots(self, d: i32, k: i32, h: i32, y: i32) -> Option<Word> {
        match self {
            Self::Single => Some(host(d, k, h, y)),
            Self::Opposed => Some(opposed(d, k, h, y)),
            Self::Junction(rim) => rim.slots(d, k, h, y),
        }
    }
}

fn mirrored_rows(d: i32, k: i32) -> i32 {
    if k < d { (k - 1) & !1 } else { 0 }
}

/// In the east-facing ZZX frame an anti-diagonal reflection exchanges
/// NE/SW. For a south cap this gives the same bulk clock as a west cap
/// before its five slots are reversed. Only the two north diagonal
/// contacts need adjusting for the padded bulk's choice of hook on ties.
#[derive(Clone, Copy)]
pub(super) struct Rim {
    dir: Direction,
    low: bool,
    high: bool,
    opposite_open: bool,
}

impl Rim {
    pub(super) fn new(face: Face, conn: Connectivity) -> Self {
        let open =
            |v: IVec2| conn.has_open_edge(Direction::try_from(v.extend(0)).expect("cardinal axis"));
        let mut normal = face.normal;
        if face.temporal == Basis::Z {
            normal.y = -normal.y;
        }
        Self {
            dir: Direction::try_from(normal.extend(0)).expect("cardinal axis"),
            low: open(-face.tangent),
            high: open(face.tangent),
            opposite_open: open(-face.normal),
        }
    }

    pub(super) fn reverse(self) -> bool {
        matches!(self.dir, Direction::XMINUS | Direction::YPLUS)
    }

    fn transposed(self) -> bool {
        matches!(self.dir, Direction::XMINUS | Direction::YMINUS)
    }

    pub(super) fn corner_slot(self) -> Option<usize> {
        self.low.then_some(if self.transposed() { 3 } else { 2 })
    }

    /// Slot words and h,y are expressed in each cap's local frame.
    /// None retains the padded host tile (or the other cap's override).
    fn slots(self, d: i32, k: i32, h: i32, y: i32) -> Option<Word> {
        let k = if self.reverse() { d + 1 - k } else { k };
        let top = mirrored_rows(d, k);
        let moving = top > 0;
        let z = (h + y) % 2 == 0;
        let lo = self.low;
        let hi = self.high;
        let north = self.dir == Direction::YPLUS;
        let word = if self.transposed() {
            match (h, y) {
                (-1, 0) if lo && k <= 2 => [0, 1, 3, 4],
                (-1, 1) if lo && moving => [2, 0, 4, 3],
                (-1, y) if (1..=top).contains(&y) => host(d, k, h, y),
                (-1, y) if y == 1 && lo => [0, 3, 1, 4],
                (-1, _) if z && y < d => [0, 1, 3, 4],
                (-1, _) if !z && y > 0 && y < d - 1 && k < d => [0, 3, 1, 4],
                (-2, 1) if lo && moving => [0, 1, 2, 3],
                (-2, y) if z && (1..=top).contains(&y) => [0, 1, 2, 3],
                (-3, 0) if lo && moving => [0, 1, 3, 4],
                (-3, y) if z && y < top => {
                    if lo && y <= 3 {
                        [0, 3, 1, 4]
                    } else {
                        [0, 1, 3, 4]
                    }
                }
                _ => return None,
            }
        } else {
            match (h, y) {
                (-2, 0) if north && !lo && moving => [0, 1, 2, 4],
                (-2, y) if north && hi && y == d - 2 && k < d => [0, 1, 2, 4],
                (-1, 0) if lo && k > 2 => [0, 2, 3, 4],
                (-2, 0) if lo && moving => [0, 2, 1, 4],
                (-1, 1) if lo && moving => [2, 0, 4, 3],
                (-2, 1) if lo && moving => [0, 1, 2, 3],
                (-3, 2) if lo && top >= 4 => [0, 2, 3, 4],
                (-1, y) if hi && y == d - 1 && k < d => [0, 2, 3, 4],
                (-2, 1) if hi && d == 3 && k < d && self.opposite_open => [0, 2, 1, 4],
                (-1 | -2, y) if moving && (1..=top + i32::from(h == -1)).contains(&y) => {
                    host(d, k, h, y)
                }
                _ => return None,
            }
        };
        Some(if self.reverse() {
            word.map(|v| super::SLOTS - 1 - v)
        } else {
            word
        })
    }
}

/// Distance from the nearest wall determines the transition to the
/// ordinary junction sweep. At d=3 and 5 the two rims overlap.
fn opposed(d: i32, k: i32, h: i32, y: i32) -> Word {
    let west = 2 * h < -d;
    let h = if west { -d - h } else { h };
    if d >= 7 {
        if !west {
            return host(d, k, h, y);
        }
        if h <= -2 {
            // In the positive end's frame x = -h at the west rim.
            let z = (y - h) % 2 != 0;
            return match (h, z) {
                (-2, true) => [1, 2, 3, 4],
                (-3, true) => [0, 1, 3, 4],
                (-3, false) => [1, 3, 2, 4],
                (_, true) => Z,
                (_, false) => X,
            };
        }
    }
    if d == 3 && (y == 0 || y == d) {
        return if y == 0 { [0, 1, 2, 4] } else { [0, 2, 1, 4] };
    }
    if d == 5 && h == -2 {
        let end = k == 1 || k == d;
        if (west && !end && y == 1) || (!west && (y == 4 || end && y == 2)) {
            return [0, 1, 3, 4];
        }
    }
    if west {
        let mut slots = unpadded(d, d + 1 - k, h, d - y);
        slots.reverse();
        slots.map(|slot| super::SLOTS - 1 - slot)
    } else {
        unpadded(d, k, h, y)
    }
}
