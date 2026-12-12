//! In cap coordinates, `h`
//! counts check columns from the seam, `y` is the row, and `k` is the first
//! joined row. A corner word lists NW, NE, SW and SE slots in that order.
//! The host uses row order for Z hooks and column order for X hooks. Turning
//! the host through 180 degrees reverses these ranks. The short clock
//! alternates sweep directions. The flagged clock uses an extra slot to
//! couple both arms south last, independent of the face orientation.
use bloq_graph::Basis;
use glam::IVec2;

const HOST_Z: [usize; 4] = [0, 1, 2, 3];
const HOST_X: [usize; 4] = [0, 2, 1, 3];
const EAST_Z: [usize; 4] = [1, 0, 3, 2];
const EAST_X: [usize; 4] = [2, 0, 4, 1];
const SHIFT_Z: [usize; 4] = [3, 1, 4, 2];
const SHIFT_X: [usize; 4] = [2, 1, 4, 3];

#[derive(Clone, Copy)]
struct Corner {
    east: bool,
    south: bool,
}
impl Corner {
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
        -3 if offset > 0 => [0, 2, 1, 4],
        -3 => HOST_X,
        -2 if !z => {
            if offset >= 0 {
                EAST_X
            } else {
                [0, 2, 1, 4]
            }
        }
        -2 if offset > 0 => EAST_Z,
        -2 if offset >= -1 => [1, 0, 2, 3],
        -2 => HOST_Z,
        -1 if z => {
            if offset >= 0 {
                [1, 0, 4, 3]
            } else if offset == -1 {
                [0, 1, 3, 4]
            } else {
                EAST_Z
            }
        }
        -1 => {
            if offset >= 0 {
                SHIFT_Z
            } else if offset == -1 {
                [3, 0, 4, 1]
            } else {
                EAST_X
            }
        }
        0 if z => EAST_Z,
        0 if offset == -1 => [0, 3, 2, 4],
        0 => SHIFT_X,
        1 if z => {
            if offset == -1 {
                [0, 1, 3, 4]
            } else {
                HOST_Z
            }
        }
        1 => match offset {
            -2 => [2, 1, 3, 4],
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
            1.. => [1, 0, 4, 3],
            0 => EAST_Z,
            -1 if h + y >= d => HOST_Z,
            -1 => [0, 1, 2, 4],
            _ => [0, 2, 1, 4],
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
            [0, 1, 2, 4]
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
        return [0, 1, 3, 4];
    }
    if y == 0 || y < k {
        return HOST_Z;
    }
    if b == Basis::Z {
        return [1, 3, 2, 4];
    }
    if y == k { [1, 2, 4, 3] } else { [0, 2, 3, 4] }
}

#[derive(Clone, Copy)]
pub(super) struct Round {
    pub d: i32,
    pub k: i32,
    pub reflected: bool,
}

/// At small distances a short unflagged hook can cost a substantial fraction
/// of the code distance. Keep the five-slot flagged schedule there.
pub(super) fn slots(d: i32) -> usize {
    if d <= 7 {
        super::super::mixed_seam::SLOTS
    } else {
        4
    }
}

impl Round {
    pub(super) fn short(self) -> bool {
        slots(self.d) == 4
    }

    /// Reverse the clock as well as the spatial axes on the opposed face, so
    /// the two halves of the host agree on the middle column.
    pub(super) fn reversed(self) -> bool {
        self.short() && (self.reflected ^ ((self.d - self.k) % 2 != 0))
    }

    fn sweep(self, rank: usize) -> usize {
        if self.reversed() { 3 - rank } else { rank }
    }

    /// The reversed sweep visits the tip before its two unjoined neighbors.
    /// Include Y on that site explicitly so the joined check commutes with both.
    pub(super) fn tip(self, b: Basis) -> (usize, usize) {
        debug_assert!(self.reversed());
        let arm = usize::from(b == Basis::X);
        (arm, self.sweep(3 - arm))
    }

    /// The arm coupling to data in slots 0 and 2 can meet the link once
    /// before and once after the second data gate.
    pub(super) fn early_arm(self) -> usize {
        usize::from(self.reversed())
    }

    pub(super) fn css(self, h: i32, y: i32, b: Basis, delta: IVec2) -> usize {
        let c = Corner {
            east: delta.x > 0,
            south: delta.y < 0,
        };
        let z = b == Basis::Z;
        if self.short() {
            // Switch X checks to row order along a whole diagonal at a
            // time. Adjacent X checks must swap their NE/SW ranks together.
            let rows = z || (h >= 1 && y >= self.k + h - 1);
            return self.sweep(c.rank(rows, false));
        }
        if h < -3 {
            let rank = c.rank(z, false);
            return if self.reflected { 3 - rank } else { rank };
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
                    [4, 2, 1, 0]
                } else {
                    let swap = usize::from(!z && y != 1);
                    [3, 4, 1 + swap, 2 - swap]
                }
            } else if !z {
                if y + 1 == d {
                    [3, 0, 2, 1]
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
                return (if offset == -1 { [3, 0, 4, 1] } else { EAST_X })[c.index()];
            }
            if offset == -1 {
                return (if diagonal >= self.d {
                    [3, 0, 4, 1]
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
        if self.short() {
            let rows = b == Basis::Z || a == 1;
            let c = Corner {
                east: a == 1,
                south,
            };
            return self.sweep(c.rank(rows, false));
        }
        let (north, last, _) = self.arm(y, b, a);
        if south { last } else { north }
    }
    pub(super) fn link(self, y: i32, b: Basis, a: usize, uncompute: bool) -> usize {
        if self.short() {
            return if b == Basis::Z {
                2 + usize::from(a == self.early_arm())
            } else {
                self.sweep(3 * (1 - a))
            };
        }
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
            -2 if z => [3, 2, 1, 0],
            -2 => [4, 1, 2, 0],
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
        return if center { [3, 0, 2, 1] } else { [1, 2, 4, 3] };
    }
    if y == d {
        return [0, 1, 4, 3];
    }
    if center {
        return [3, 4, 1, 2];
    }
    [2, 1, 3 + usize::from(y == k), 3 + usize::from(y != k)]
}
