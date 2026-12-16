//! Five entangling slots between reset and readout. In cap coordinates, `h`
//! counts check columns from the seam, `y` is the row, and `k` is the first
//! joined row. A corner word lists NW, NE, SW and SE slots in that order.
//! The host bulk ranks Z corners by row and X corners by column. Turning
//! the host through 180 degrees reverses these ranks. The extra slot at the
//! moving tip lets both cap orientations couple their wall arms south last.
use bloq_graph::Basis;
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

const HOST_Z: Word = [0, 1, 2, 3];
const HOST_X: Word = [0, 2, 1, 3];
const EAST_Z: Word = [1, 0, 3, 2];
const EAST_X: Word = [2, 0, 3, 1];
const EAST_X_LATE: Word = [2, 0, 4, 1];
const SHIFT_Z: Word = [3, 1, 4, 2];
const SHIFT_X: Word = [2, 1, 4, 3];

// LATE leaves slot 3 idle, GAP leaves slot 2 idle. REVERSED
// reads a word after rotating the four corners by a half-turn.
const HOST_X_LATE: Word = [0, 2, 1, 4];
const HOST_Z_LATE: Word = [0, 1, 2, 4];
const REVERSED_X_LATE: Word = [4, 1, 2, 0];
const REVERSED_Z: Word = [3, 2, 1, 0];
const REVERSED_Z_LATE: Word = [4, 2, 1, 0];
const EAST_Z_GAP: Word = [1, 0, 4, 3];
const HOST_Z_GAP: Word = [0, 1, 3, 4];
const EAST_Z_EARLY: Word = [1, 0, 4, 2];
const SHIFT_Z_TURN: Word = [2, 1, 3, 4];
const SHIFT_X_TURN: Word = [1, 2, 4, 3];
const CENTER_Z: Word = [2, 0, 4, 3];
const TIP_X: Word = [3, 0, 4, 1];
const REFLECTED_TIP_X: Word = [3, 0, 2, 1];

const NARROW_OPPOSED_HALF_WIDTH: i32 = 4;
const WIDE_OPPOSED_HALF_WIDTH: i32 = 7;

fn sweep(rows: bool, east_first: bool) -> Word {
    match (rows, east_first) {
        (true, false) => HOST_Z,
        (false, false) => HOST_X,
        (true, true) => EAST_Z,
        (false, true) => EAST_X,
    }
}

fn with_idle(word: Word, idle: usize) -> Word {
    word.map(|rank| rank + usize::from(rank >= idle))
}

/// The three host columns bordering a cap turn row and column sweeps around
/// the approaching seam. On the cap side only the two arm columns and their
/// immediate neighbor need this stagger.
fn moving_rim(h: i32, y: i32, d: i32, k: i32, b: Basis) -> Word {
    let z = b == Basis::Z;
    let offset = y - k;
    match h {
        -3 if z => HOST_Z,
        -3 if offset > 0 => HOST_X_LATE,
        -3 => HOST_X,
        -2 if !z && offset >= 0 => EAST_X_LATE,
        -2 if !z => HOST_X_LATE,
        -2 if offset > 0 => EAST_Z,
        -2 if offset >= -1 => [1, 0, 2, 3],
        -2 => HOST_Z,
        -1 if z => match offset {
            0.. => EAST_Z_GAP,
            -1 => HOST_Z_GAP,
            _ => EAST_Z,
        },
        -1 => match offset {
            0.. => SHIFT_Z,
            -1 => TIP_X,
            _ => EAST_X_LATE,
        },
        0 if z => EAST_Z,
        0 if offset == -1 => [0, 3, 2, 4],
        0 => SHIFT_X,
        1 if z && offset == -1 => HOST_Z_GAP,
        1 if z => HOST_Z,
        1 => match offset {
            -2 => SHIFT_Z_TURN,
            -1 => [3, 0, 4, 2],
            _ => [1, 2, 3, 4],
        },
        2 if y == 0 => HOST_Z,
        2 if y == d => SHIFT_X,
        2 if z => match offset {
            1.. => EAST_X,
            0 => SHIFT_Z,
            -1 => SHIFT_X,
            _ => HOST_Z,
        },
        2 => match offset {
            1.. => EAST_Z_GAP,
            0 => EAST_Z,
            -1 if h + y >= d => HOST_Z,
            -1 => HOST_Z_LATE,
            _ => HOST_X_LATE,
        },
        _ => unreachable!("rim columns run from -3 to 2"),
    }
}

fn closing_rim(h: i32, y: i32, d: i32, k: i32, b: Basis) -> Word {
    if h <= 0 {
        if b == Basis::X {
            return HOST_X;
        }
        return if h == -1 && y > 1 {
            HOST_Z_LATE
        } else {
            HOST_Z
        };
    }
    if h == 1 {
        return HOST_Z;
    }
    if y == 0 && k != 1 {
        return EAST_Z;
    }
    if y == d {
        return HOST_Z_GAP;
    }
    if y == 0 || y < k {
        return HOST_Z;
    }
    if b == Basis::Z {
        return [1, 3, 2, 4];
    }
    if y == k { SHIFT_X_TURN } else { [0, 2, 3, 4] }
}

#[derive(Clone, Copy)]
pub(super) struct Round {
    pub d: i32,
    /// First joined check row. Counts down from d to 1. The seam
    /// data at row k - 1 retires after this round's couplings.
    pub k: i32,
    pub reflected: bool,
}

impl Round {
    /// Join the native NW sweep to the rim. The physical NW corner
    /// can lie in any quadrant in the cap's frame. None keeps the
    /// original tile, including its trailing idle slot.
    pub(super) fn single(self, h: i32, y: i32, b: Basis, first: IVec2) -> Option<Word> {
        let z = b == Basis::Z;
        let east = first.x > 0;
        let south = first.y < 0;
        if !east && !south {
            return (h >= -3).then(|| self.css(h, y, b));
        }
        let moving = self.k > 2 && self.k < self.d;
        // At the first odd row reached by the tip, turn the two
        // columns together so both visits to each shared edge agree.
        let pivot = self.k | 1;
        if east && moving && pivot < self.d && y >= pivot && matches!(h, -3 | -2) {
            let word = match (h, z) {
                (-3, true) => REVERSED_Z_LATE,
                (-3, false) => [4, 1, 3, 0],
                (_, true) => CENTER_Z,
                (_, false) if y == pivot => REFLECTED_TIP_X,
                _ => TIP_X,
            };
            return Some(word);
        }
        // The opening has no wall yet. Move the turn away from the seam
        // only far enough to clear the active rim on subsequent rounds.
        let edge = match self.k {
            _ if self.k == self.d || self.d == 3 => -1,
            1 | 2 => -2,
            _ if east => -3,
            _ => -4,
        };
        // The innermost transition column starts in the southwest.
        // Stagger its idle slot with the outer one or two columns.
        let (east_first, idle) = match edge - h {
            ..0 => return Some(self.css(h, y, b)),
            0 => (false, usize::from(!z)),
            1 if !east => (false, if z { 3 } else { 2 }),
            1 => (true, usize::from(!z)),
            2 if east && south => (true, if z { 2 } else { 0 }),
            _ => return None,
        };
        let [nw, ne, sw, se] = sweep(z, east_first);
        Some(with_idle([sw, se, nw, ne], idle))
    }

    /// Turn both sweeps inward and rotate their junction by half a turn
    /// on alternate rounds. A narrow junction uses four columns. Once
    /// each side fits a three-column rim, a bulk column, two transition
    /// columns and an inner column, grow the inner sweep with the host.
    pub(super) fn opposed(self, h: i32, y: i32, b: Basis) -> Word {
        let half = self.d / 2;
        if half < NARROW_OPPOSED_HALF_WIDTH {
            return self.css(h, y, b);
        }

        // Count columns inward from the edge of the rotating center.
        let wide = half >= WIDE_OPPOSED_HALF_WIDTH;
        let edge = if wide { -5 } else { 1 - half };
        if h > edge {
            return Self {
                reflected: false,
                ..self
            }
            .css(h, y, b);
        }
        let z = b == Basis::Z;
        let left = self.reflected ^ ((self.d - self.k) % 2 != 0);
        if h == edge {
            // Only the narrow junction must delay the right X sweep by one slot.
            return match (z, wide || left) {
                (true, _) => HOST_Z,
                (false, true) => HOST_X_LATE,
                (false, false) => with_idle(HOST_Z, 0),
            };
        }

        let mut word = if wide && h == edge - 1 {
            match (left, z) {
                (true, true) => REVERSED_Z_LATE,
                (true, false) => [4, 1, 3, 0],
                (false, true) => SHIFT_Z_TURN,
                (false, false) => SHIFT_X_TURN,
            }
        } else if wide {
            match (left, z) {
                (_, true) => CENTER_Z,
                (true, false) => SHIFT_Z,
                (false, false) => EAST_Z_EARLY,
            }
        } else {
            match (left, z) {
                (true, true) => CENTER_Z,
                (true, false) => TIP_X,
                (false, true) => EAST_Z_EARLY,
                (false, false) => SHIFT_X,
            }
        };
        if left {
            word.reverse();
        }
        word
    }

    pub(super) fn css(self, h: i32, y: i32, b: Basis) -> Word {
        let z = b == Basis::Z;
        if h < -3 {
            sweep(z, false)
        } else if self.k == self.d {
            self.opening(h, y, z)
        } else if h >= 3 {
            self.extension(h, y, z)
        } else if self.reflected && h < 0 {
            reflected_host(self.d, self.k, h, y, b)
        } else if self.k <= 2 {
            closing_rim(h, y, self.d, self.k, b)
        } else {
            moving_rim(h, y, self.d, self.k, b)
        }
    }

    fn opening(self, h: i32, y: i32, z: bool) -> Word {
        let d = self.d;
        if h >= 2 {
            return with_idle(sweep(z && h + y <= d, true), 2);
        }
        if self.reflected && h < 0 {
            // Turn the host columns into the common opening order at h=0.
            return match (h, z) {
                (-3, _) => sweep(z, false).map(|rank| 3 - rank),
                (-2, true) if y + 1 == d => REVERSED_Z_LATE,
                (-2, false) if y != 1 => [3, 4, 2, 1],
                (-2, _) => [3, 4, 1, 2],
                (_, false) if y + 1 == d => REFLECTED_TIP_X,
                (_, false) => [2, 4, 0, 3],
                (_, true) if y == d => [0, 1, 4, 2],
                (_, true) => [3, 4, usize::from(y == 1), 2],
            };
        }
        if h == 0 && z && y + 1 == d {
            return [1, 0, 2, 3];
        }
        let word = sweep(z, h == 1);
        if !z && h >= 0 {
            with_idle(word, 3)
        } else {
            word
        }
    }

    /// The diagonal through the far corner separates horizontal and
    /// vertical Z hooks ahead of the tip. Behind it, swap hook axes and
    /// move the idle slot to the start of the sweep.
    fn extension(self, h: i32, y: i32, z: bool) -> Word {
        let offset = y - self.k;
        let closing = self.k <= 2;
        let diagonal = h + y;
        if !closing && h == 3 && y > 0 && offset < 0 {
            if !z {
                return if offset == -1 { TIP_X } else { EAST_X_LATE };
            }
            if offset == -1 {
                return if diagonal >= self.d {
                    TIP_X
                } else {
                    [0, 1, 3, 2]
                };
            }
        }
        if offset < 0 {
            return sweep(z && (closing || diagonal <= self.d), !closing);
        }
        if !closing && z && offset == 0 && diagonal >= self.d {
            return TIP_X;
        }
        with_idle(sweep(!z, !closing), 0)
    }

    /// Both arms visit south last. A flag therefore folds into the next
    /// comparison of the check immediately below this one.
    pub(super) fn wall(self, y: i32, kind: Extraction) -> WallSchedule {
        debug_assert!((self.k..self.d).contains(&y));
        let closing = self.k <= 2;
        if kind == Extraction::FlaggedCat {
            // The right arm leads until the final two rounds.
            let early = usize::from(!closing);
            return WallSchedule {
                data: [early, 1 - early].map(|start| [start + 1, start + 2]),
                links: SmallVec::from_buf(flagged_links(early)),
            };
        }
        // A parity meter can couple to the link between data visits.
        // Each row gives [north, south, link] for the left and right arms.
        let [left, right] = match (closing, y - self.k) {
            (false, offset) => [[1, 4, 3], [0, (offset + 1).min(3) as usize, 4]],
            (true, 0) => [[0, 1, 3], [0, 3, 4]],
            (true, _) => [[0, 3, 4], [1, 4, 3]],
        };
        WallSchedule {
            data: [left, right].map(|[north, south, _]| [north, south]),
            links: smallvec![(left[2], 0, LINK), (right[2], 1, LINK)],
        }
    }
}

/// Three columns turn the physical host order into the same south-last wall
/// clock on either face. The adjacent column changes corner order as the tip passes.
fn reflected_host(d: i32, k: i32, h: i32, y: i32, b: Basis) -> Word {
    let z = b == Basis::Z;
    let behind = y >= k;
    if k > 2 {
        return match h {
            -3 if z => [4, 3, 1, 0],
            -3 => [3, 1, 2, 0],
            -2 if z => REVERSED_Z,
            -2 => REVERSED_X_LATE,
            _ if z => [2, usize::from(y + 1 == k), 4, 3],
            _ => [3, usize::from(behind), 4, 1 + usize::from(behind)],
        };
    }
    let center = d + 2 * h == 1;
    if h <= -2 {
        if z {
            return [2 - usize::from(h == -2 && !behind), 0, 4, 3];
        }
        return [3, usize::from(h == -3 || y <= k || center), 4, 2];
    }
    if !z {
        return if center {
            REFLECTED_TIP_X
        } else {
            SHIFT_X_TURN
        };
    }
    if y == d {
        return [0, 1, 4, 3];
    }
    if center {
        return [3, 4, 1, 2];
    }
    [2, 1, 3 + usize::from(y == k), 3 + usize::from(y != k)]
}
