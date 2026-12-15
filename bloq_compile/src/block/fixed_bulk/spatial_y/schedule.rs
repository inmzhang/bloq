//! Five entangling slots between reset and readout. In cap coordinates, `h`
//! counts check columns from the seam, `y` is the row, and `k` is the first
//! joined row. A corner word lists NW, NE, SW and SE slots in that order.
//! The host bulk ranks Z corners by row and X corners by column. Turning
//! the host through 180 degrees reverses these ranks. The extra slot at the
//! moving tip lets both cap orientations couple their wall arms south last.
use bloq_graph::Basis;
use glam::IVec2;

const HOST_Z: [usize; 4] = [0, 1, 2, 3];
const HOST_X: [usize; 4] = [0, 2, 1, 3];
const EAST_Z: [usize; 4] = [1, 0, 3, 2];
const EAST_X: [usize; 4] = [2, 0, 4, 1];
const SHIFT_Z: [usize; 4] = [3, 1, 4, 2];
const SHIFT_X: [usize; 4] = [2, 1, 4, 3];

// LATE leaves slot 3 idle, GAP leaves slot 2 idle. REVERSED
// reads a word after rotating the four corners by a half-turn.
const HOST_X_LATE: [usize; 4] = [0, 2, 1, 4];
const HOST_Z_LATE: [usize; 4] = [0, 1, 2, 4];
const REVERSED_X_LATE: [usize; 4] = [4, 1, 2, 0];
const REVERSED_Z: [usize; 4] = [3, 2, 1, 0];
const REVERSED_Z_LATE: [usize; 4] = [4, 2, 1, 0];
const EAST_Z_GAP: [usize; 4] = [1, 0, 4, 3];
const HOST_Z_GAP: [usize; 4] = [0, 1, 3, 4];
const EAST_Z_EARLY: [usize; 4] = [1, 0, 4, 2];
const SHIFT_Z_TURN: [usize; 4] = [2, 1, 3, 4];
const SHIFT_X_TURN: [usize; 4] = [1, 2, 4, 3];
const CENTER_Z: [usize; 4] = [2, 0, 4, 3];
const TIP_X: [usize; 4] = [3, 0, 4, 1];
const REFLECTED_TIP_X: [usize; 4] = [3, 0, 2, 1];

const NARROW_OPPOSED_HALF_WIDTH: i32 = 4;
const WIDE_OPPOSED_HALF_WIDTH: i32 = 7;

#[derive(Clone, Copy)]
struct Corner {
    east: bool,
    south: bool,
}

impl Corner {
    fn new(delta: IVec2) -> Self {
        Self {
            east: delta.x > 0,
            south: delta.y < 0,
        }
    }

    fn index(self) -> usize {
        2 * usize::from(self.south) + usize::from(self.east)
    }

    /// Rank the corner in a row-first or column-first sweep.
    fn rank(self, rows: bool, east_first: bool) -> usize {
        let x = usize::from(self.east != east_first);
        let y = usize::from(self.south);
        if rows { 2 * y + x } else { 2 * x + y }
    }
}

/// The three host columns bordering a cap turn row and column sweeps around
/// the approaching seam. On the cap side only the two arm columns and their
/// immediate neighbor need this stagger.
fn moving_rim(h: i32, y: i32, d: i32, k: i32, b: Basis) -> [usize; 4] {
    let z = b == Basis::Z;
    let offset = y - k;
    match h {
        -3 if z => HOST_Z,
        -3 if offset > 0 => HOST_X_LATE,
        -3 => HOST_X,
        -2 if !z && offset >= 0 => EAST_X,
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
            _ => EAST_X,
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
            1.. => [2, 0, 3, 1],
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

fn closing_rim(h: i32, y: i32, d: i32, k: i32, b: Basis) -> [usize; 4] {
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
    pub(super) fn single(
        self,
        h: i32,
        y: i32,
        b: Basis,
        delta: IVec2,
        first: IVec2,
    ) -> Option<usize> {
        let z = b == Basis::Z;
        let c = Corner::new(delta);
        let start = Corner::new(first);
        if !start.east && !start.south {
            return (h >= -3).then(|| self.css(h, y, b, delta));
        }
        let half_turn = start.east && start.south;
        let moving = self.k > 2 && self.k < self.d;
        // At the first odd row reached by the tip, turn the two
        // columns together so both visits to each shared edge agree.
        let pivot = self.k | 1;
        if start.east && moving && pivot < self.d && y >= pivot && matches!(h, -3 | -2) {
            let word = match (h, z) {
                (-3, true) => REVERSED_Z_LATE,
                (-3, false) => [4, 1, 3, 0],
                (_, true) => CENTER_Z,
                (_, false) if y == pivot => REFLECTED_TIP_X,
                _ => TIP_X,
            };
            return Some(word[c.index()]);
        }
        // The opening has no wall yet. Move the turn away from the seam
        // only far enough to clear the active rim on subsequent rounds.
        let edge = match self.k {
            _ if self.k == self.d || self.d == 3 => -1,
            1 | 2 => -2,
            _ if start.east => -3,
            _ => -4,
        };
        // The innermost transition column starts in the southwest.
        // Stagger its idle slot with the outer one or two columns.
        let south_first = IVec2::new(delta.x, -delta.y);
        let (corner, gap) = match edge - h {
            ..0 => return Some(self.css(h, y, b, delta)),
            0 => (south_first, usize::from(!z)),
            1 if !start.east => (south_first, if z { 3 } else { 2 }),
            1 => (-delta, usize::from(!z)),
            2 if half_turn => (-delta, if z { 2 } else { 0 }),
            _ => return None,
        };
        let rank = Corner::new(corner).rank(z, false);
        Some(rank + usize::from(rank >= gap))
    }

    /// Turn both sweeps inward and rotate their junction by half a turn
    /// on alternate rounds. A narrow junction uses four columns. Once
    /// each side fits a three-column rim, a bulk column, two transition
    /// columns and an inner column, grow the inner sweep with the host.
    pub(super) fn opposed(self, h: i32, y: i32, b: Basis, delta: IVec2) -> usize {
        if self.d / 2 < NARROW_OPPOSED_HALF_WIDTH {
            return self.css(h, y, b, delta);
        }
        let wide = self.d / 2 >= WIDE_OPPOSED_HALF_WIDTH;
        let inward = self.d / 2 + h;
        let in_rim = if wide { h >= -4 } else { inward > 1 };
        if in_rim {
            return Self {
                reflected: false,
                ..self
            }
            .css(h, y, b, delta);
        }
        // Evaluate the center word in a frame that turns once per round.
        let left = self.reflected ^ ((self.d - self.k) % 2 != 0);
        let delta = if left { -delta } else { delta };
        let c = Corner::new(delta);
        let z = b == Basis::Z;
        if wide {
            let word = match (left, h, z) {
                (true, -5, true) => REVERSED_Z,
                (true, -5, false) => REVERSED_X_LATE,
                (true, -6, true) => REVERSED_Z_LATE,
                (true, -6, false) => [4, 1, 3, 0],
                (false, -5, true) => HOST_Z,
                (false, -5, false) => HOST_X_LATE,
                (false, -6, true) => SHIFT_Z_TURN,
                (false, -6, false) => SHIFT_X_TURN,
                (_, _, true) => CENTER_Z,
                (true, _, false) => SHIFT_Z,
                (false, _, false) => EAST_Z_EARLY,
            };
            return word[c.index()];
        }
        let word = match (left, inward, z) {
            (true, 1, true) => REVERSED_Z,
            (true, 1, false) => REVERSED_X_LATE,
            (true, 0, true) => CENTER_Z,
            (true, 0, false) => TIP_X,
            (false, 0, true) => EAST_Z_EARLY,
            (false, 1, true) => HOST_Z,
            (false, _, false) => return 1 + c.rank(true, inward == 0),
            _ => unreachable!("central pair and its neighbors"),
        };
        word[c.index()]
    }

    pub(super) fn css(self, h: i32, y: i32, b: Basis, delta: IVec2) -> usize {
        let c = Corner::new(delta);
        let z = b == Basis::Z;
        if h < -3 {
            return c.rank(z, false);
        }
        if self.k == self.d {
            return self.opening(h, y, z, c);
        }
        if h >= 3 {
            return self.extension(h, y, z, c);
        }
        let corners = if self.reflected && h < 0 {
            reflected_host(self.d, self.k, h, y, b)
        } else if self.k <= 2 {
            closing_rim(h, y, self.d, self.k, b)
        } else {
            moving_rim(h, y, self.d, self.k, b)
        };
        corners[c.index()]
    }

    fn opening(self, h: i32, y: i32, z: bool, c: Corner) -> usize {
        let d = self.d;
        if h >= 2 {
            let rows = z && h + y <= d;
            let rank = c.rank(rows, true);
            return rank + usize::from(rank >= 2);
        }
        if self.reflected && h < 0 {
            // Turn the two host columns into the common opening order at h=0.
            if h == -3 {
                return 3 - c.rank(z, false);
            }
            let corners = if h == -2 {
                if z && y + 1 == d {
                    REVERSED_Z_LATE
                } else {
                    let swap = usize::from(!z && y != 1);
                    [3, 4, 1 + swap, 2 - swap]
                }
            } else if !z {
                if y + 1 == d {
                    REFLECTED_TIP_X
                } else {
                    [2, 4, 0, 3]
                }
            } else if y == d {
                [0, 1, 4, 2]
            } else {
                [3, 4, usize::from(y == 1), 2]
            };
            return corners[c.index()];
        }
        let rank = c.rank(z, h == 1);
        if h == 0 && z && y + 1 == d && !c.south {
            return 1 - rank;
        }
        rank + usize::from(!z && h >= 0 && rank == 3)
    }

    /// Outside the seam the idle slot moves from the end of the sweep to
    /// its start as the tip passes. The diagonal through the far corner
    /// separates horizontal and vertical Z hooks ahead of the tip.
    fn extension(self, h: i32, y: i32, z: bool, c: Corner) -> usize {
        let offset = y - self.k;
        let closing = self.k <= 2;
        let joined = offset >= 0 && y > 0;
        let diagonal = h + y;
        if !closing && h == 3 && y > 0 && offset < 0 {
            if !z {
                return (if offset == -1 { TIP_X } else { EAST_X })[c.index()];
            }
            if offset == -1 {
                return (if diagonal >= self.d {
                    TIP_X
                } else {
                    [0, 1, 3, 2]
                })[c.index()];
            }
        }
        let rows = if joined {
            !z
        } else {
            z && (closing || diagonal <= self.d)
        };
        let rank = c.rank(rows, !closing);
        let east_leads = !closing && z && offset == 0 && diagonal >= self.d && c.east;
        rank + usize::from(joined && !east_leads)
    }

    /// Triplet of north data, south data and link slots. A flagged arm always
    /// fans out, couples north, couples south, then uncomputes on the link.
    fn arm(self, y: i32, b: Basis, a: usize) -> (usize, usize, usize) {
        let closing = self.k <= 2;
        let offset = y - self.k;
        debug_assert!(offset >= 0, "only joined rows have mixed arms");
        let tip = offset == 0;
        if b == Basis::Z {
            let start = a ^ usize::from(!closing);
            return (start + 1, start + 2, start);
        }
        // The link measures the parity of the two arm controls.
        // Its byproduct follows the left arm through the remaining couplings.
        if closing {
            if a == 0 {
                (0, if tip { 1 } else { 3 }, if tip { 3 } else { 4 })
            } else {
                (
                    usize::from(!tip),
                    3 + usize::from(!tip),
                    3 + usize::from(tip),
                )
            }
        } else if a == 0 {
            (1, 4, 3)
        } else {
            (0, (offset + 1).min(3) as usize, 4)
        }
    }

    pub(super) fn wall(self, y: i32, b: Basis, a: usize, south: bool) -> usize {
        let (north, last, _) = self.arm(y, b, a);
        if south { last } else { north }
    }

    pub(super) fn link(self, y: i32, b: Basis, a: usize, uncompute: bool) -> usize {
        self.arm(y, b, a).2 + 3 * usize::from(uncompute)
    }
}

/// Three columns turn the physical host order into the same south-last wall
/// clock on either face. The adjacent column changes corner order as the tip passes.
fn reflected_host(d: i32, k: i32, h: i32, y: i32, b: Basis) -> [usize; 4] {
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
