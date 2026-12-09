//! Five entangling slots between reset and readout, built on top of `bloq`'s
//! single universal five-slot `Padded` schedule (`TL = 0 -> BR = 4` in physical
//! coordinates).
//!
//! - **Non-host neighbor cubes** and the **bulk of every host cube** (`h <= -3`
//!   from every cap) run unmodified standard `LayerSchedule::Padded`. Because
//!   every cube in the component stays on the same physical `TL -> BR` diagonal,
//!   spatial-Y host cubes compose cleanly with arbitrary spatial cubes, multi-arm
//!   networks, opposed caps, and temporal-Y blocks above/below.
//! - **Static host rim (0, 1, or 2 columns next to a cap)**: completely
//!   independent of round `t` and tip row `k`, adapting standard `Padded` to the
//!   cap's south-last family (`FAM_A` for `+X`/`-Y`, `FAM_B` for `-X`/`+Y`):
//!   - `(X, +X)` (`FAM_A`) and `(Z, +Y)` (`FAM_B`): **0** rim columns (exact match).
//!   - `(X, -Y)` (`FAM_A`) and `(Z, -X)` (`FAM_B`): **1** static rim column (`h = -1`).
//!   - `(Z, +X)`, `(Z, -Y)` (`FAM_A`) and `(X, -X)`, `(X, +Y)` (`FAM_B`): **2**
//!     static rim columns (`h = -2, -1`).
//! - **Mixed wall (`h = 0, y >= k`)**: one static `FlaggedCat` word and one
//!   static `ParityMeter` word per family, independent of `y`, `k`, and `d`.
//! - **Extension (`h >= 2`)**: two mirror-`Padded` words (`ext[0]`, `ext[1]`),
//!   switching hook orientation geometrically across the wake `y >= k` and
//!   anti-diagonal `h + y <= d`.
use bloq_graph::{Basis, Direction};
use glam::IVec2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Family {
    A,
    B,
}

/// South-last cap schedule family (`FAM_A` or `FAM_B`).
#[derive(Clone, Copy)]
struct FamilySpec {
    /// Non-wall seam `h = 0, y < k` (`[Z, X]`).
    seam: [[usize; 4]; 2],
    /// Non-wall `h = 1, y < k` (`[Z, X]`).
    seam_right: [[usize; 4]; 2],
    /// Extension `h >= 2` universal `Padded` pair (`[H, V]`).
    ext: [[usize; 4]; 2],
    /// Wall `Z` (`FlaggedCat`) per arm: `(north, south, fan_in)` with `uncomp = fan_in + 3`.
    wall_z: [(usize, usize, usize); 2],
    /// Wall `X` (`ParityMeter`) per arm: `(north, south, link)`.
    wall_x: [(usize, usize, usize); 2],
}

/// Family A (`(+X, X)`, `(-Y, X)`, `(+X, Z)`, `(-Y, Z)`).
const FAM_A: FamilySpec = FamilySpec {
    seam: [[1, 0, 3, 2], [0, 1, 2, 4]],
    seam_right: [[0, 2, 3, 4], [1, 2, 3, 4]],
    ext: [[0, 2, 3, 4], [0, 2, 1, 4]],
    wall_z: [(1, 2, 0), (2, 3, 1)],
    wall_x: [(0, 2, 3), (2, 4, 0)],
};

/// Family B (`(+Y, Z)`, `(-X, Z)`, `(-X, X)`, `(+Y, X)`).
const FAM_B: FamilySpec = FamilySpec {
    seam: [[2, 0, 4, 3], [2, 1, 4, 3]],
    seam_right: [[0, 1, 2, 3], [1, 0, 4, 2]],
    ext: [[1, 0, 4, 2], [3, 0, 4, 2]],
    wall_z: [(2, 3, 1), (1, 2, 0)],
    wall_x: [(2, 4, 0), (0, 2, 3)],
};

/// Rotate a canonical `[TL, TR, BL, BR]` corner word by 180 degrees.
const fn rot180(w: [usize; 4]) -> [usize; 4] {
    [w[3], w[2], w[1], w[0]]
}

const fn rot180_pair(pair: [[usize; 4]; 2]) -> [[usize; 4]; 2] {
    [rot180(pair[0]), rot180(pair[1])]
}

/// Static host-rim adapter words `[H, V]` in cap canonical coordinates.
const FAM_A_HOST: [[usize; 4]; 2] = [[0, 1, 2, 4], [0, 3, 2, 4]];
const FAM_B_HOST: [[usize; 4]; 2] = [[2, 0, 4, 3], [2, 0, 4, 1]];
const FAM_B_HOST_ROT180: [[usize; 4]; 2] = rot180_pair(FAM_B_HOST);
const RIM_A_1COL: [[usize; 4]; 2] = [[0, 1, 3, 4], [0, 3, 1, 4]];
const RIM_B_1COL: [[usize; 4]; 2] = [[1, 0, 4, 3], [3, 0, 4, 1]];
const RIM_A_2COL_H2: [[usize; 4]; 2] = [[3, 4, 0, 2], [1, 4, 0, 3]];
const RIM_A_2COL_H1: [[usize; 4]; 2] = [[0, 1, 2, 4], [0, 3, 1, 4]];
const RIM_B_2COL_H1: [[usize; 4]; 2] = rot180_pair(RIM_A_2COL_H2);
const RIM_B_XMINUS_H2: [[usize; 4]; 2] = rot180_pair(RIM_A_2COL_H1);
const RIM_B_YPLUS_H2: [[usize; 4]; 2] = [[3, 2, 1, 0], [4, 1, 2, 0]];

const fn one_col_rim(
    h: i32,
    h1: [[usize; 4]; 2],
    host: [[usize; 4]; 2],
    hi: usize,
) -> Option<[usize; 4]> {
    match h {
        -1 => Some(h1[hi]),
        0 => Some(host[hi]),
        _ => None,
    }
}

const fn two_col_rim(
    h: i32,
    d: u32,
    h2: [[usize; 4]; 2],
    h1: [[usize; 4]; 2],
    host: [[usize; 4]; 2],
    hi: usize,
) -> Option<[usize; 4]> {
    // At d >= 7, shift the 2-column bridge one column deeper (`h = -3, -2`)
    // so `h = -1` runs cap-aligned universal `Padded` (`FAM_A_HOST` /
    // `FAM_B_HOST`), keeping the `TL -> BR` diagonal away from the retiring
    // seam even on closed-Z cubes and leaving at least one standard `Padded`
    // column between opposed rims for all d >= 5.
    let shift = if d >= 7 { -1 } else { 0 };
    match h - shift {
        -2 => Some(h2[hi]),
        -1 => Some(h1[hi]),
        _ if h >= shift && h <= 0 => Some(host[hi]),
        _ => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct CapClock {
    family: Family,
    spec: FamilySpec,
}

impl CapClock {
    /// Clock for a cap pointing in `cap_dir` (host -> cap) on a host with
    /// temporal basis `temporal`.
    pub(super) fn new(cap_dir: Direction, temporal: Basis) -> Self {
        let (family, spec) = match (cap_dir, temporal) {
            (Direction::XPLUS | Direction::YMINUS, Basis::X | Basis::Z) => (Family::A, FAM_A),
            (Direction::XMINUS | Direction::YPLUS, Basis::X | Basis::Z) => (Family::B, FAM_B),
            _ => unreachable!("spatial-Y cap direction must be spatial"),
        };
        Self { family, spec }
    }

    pub(super) const fn is_fam_a(self) -> bool {
        matches!(self.family, Family::A)
    }

    #[inline]
    pub(super) fn corner_index(delta: IVec2) -> usize {
        2 * usize::from(delta.y < 0) + usize::from(delta.x > 0)
    }

    /// Number of static host-rim adapter columns (0, 1, or 2) for `(cap_dir, temporal)`.
    pub(super) fn rim_width(cap_dir: Direction, temporal: Basis) -> usize {
        match (temporal, cap_dir) {
            (Basis::X, Direction::XPLUS) | (Basis::Z, Direction::YPLUS) => 0,
            (Basis::X, Direction::YMINUS) | (Basis::Z, Direction::XMINUS) => 1,
            (Basis::Z, Direction::XPLUS | Direction::YMINUS)
            | (Basis::X, Direction::XMINUS | Direction::YPLUS) => 2,
            (_, Direction::ZPLUS | Direction::ZMINUS) => {
                unreachable!("spatial-Y cap direction must be spatial")
            }
        }
    }

    /// Static host-rim adapter word (`[TL, TR, BL, BR]` in `cap_dir`'s canonical
    /// coordinates) for column `h <= 0`, or `None` when the tile uses unmodified
    /// standard `LayerSchedule::Padded`.
    ///
    /// At `d == 3` with opposed caps, the two interior columns (`col = 1, 2`)
    /// form the universal `FAM_B -> FAM_A` bridge directly (`RIM_A_2COL_H2`,
    /// `RIM_A_2COL_H1` in the `FAM_A` cap's canonical coordinates). At `d >= 5`,
    /// the two opposed caps' rims have total width at most `2 + 1 = 3 <= d - 1`
    /// and never overlap.
    pub(super) fn host_rim_word(
        cap_dir: Direction,
        temporal: Basis,
        d: u32,
        h: i32,
        canon_vertical: bool,
    ) -> Option<[usize; 4]> {
        let hi = usize::from(canon_vertical);
        match (temporal, cap_dir) {
            // 0-column exact matches with standard Padded:
            (Basis::X, Direction::XPLUS) | (Basis::Z, Direction::YPLUS) => None,
            // 1-column static rim (`h = 0` is only reached on non-host transverse arms):
            (Basis::X, Direction::YMINUS) => one_col_rim(h, RIM_A_1COL, FAM_A_HOST, hi),
            (Basis::Z, Direction::XMINUS) => one_col_rim(h, RIM_B_1COL, FAM_B_HOST, hi),
            // 2-column static bridge:
            (Basis::Z, Direction::XPLUS | Direction::YMINUS) => {
                two_col_rim(h, d, RIM_A_2COL_H2, RIM_A_2COL_H1, FAM_A_HOST, hi)
            }
            (Basis::X, Direction::XMINUS) => {
                two_col_rim(h, d, RIM_B_XMINUS_H2, RIM_B_2COL_H1, FAM_B_HOST, hi)
            }
            (Basis::X, Direction::YPLUS) => {
                two_col_rim(h, d, RIM_B_YPLUS_H2, RIM_B_2COL_H1, FAM_B_HOST, hi)
            }
            (_, Direction::ZPLUS | Direction::ZMINUS) => {
                unreachable!("spatial-Y cap direction must be spatial")
            }
        }
    }

    /// Exact `d == 3` opposed-cap bridge in the `FAM_A` cap's canonical coords
    /// (`h = -2` borders the `FAM_B` cap, `h = -1` borders the `FAM_A` cap;
    /// `h = -3, 0` are closed boundary columns on non-host transverse arms).
    pub(super) fn opposed_d3_word(h: i32, canon_vertical: bool) -> Option<[usize; 4]> {
        let hi = usize::from(canon_vertical);
        match h {
            -3 => Some(FAM_B_HOST_ROT180[hi]),
            -2 => Some(RIM_A_2COL_H2[hi]),
            -1 => Some(RIM_A_2COL_H1[hi]),
            0 => Some(FAM_A_HOST[hi]),
            _ => None,
        }
    }

    /// Slot for a non-wall cap CSS check (`h >= 0`).
    pub(super) fn css(self, d: i32, k: i32, h: i32, y: i32, b: Basis, delta: IVec2) -> usize {
        debug_assert!(
            h >= 0,
            "host CSS checks use standard Padded or host_rim_word"
        );
        let z = b == Basis::Z;
        let word = if k == d && self.family == Family::A {
            match h {
                0 => {
                    if z {
                        [0, 1, 2, 3]
                    } else {
                        [0, 2, 1, 4]
                    }
                }
                1 => {
                    if z {
                        [1, 0, 3, 2]
                    } else {
                        [2, 0, 4, 1]
                    }
                }
                _ => FAM_B.ext[usize::from(!(z && h + y <= d))],
            }
        } else if h == 0 {
            if self.family == Family::A && (k <= 2 || (y == 0 && z)) {
                if z { [0, 1, 2, 3] } else { [0, 2, 1, 4] }
            } else if self.family == Family::A && !z && y + 1 == k {
                [0, 3, 2, 4]
            } else {
                self.spec.seam[usize::from(!z)]
            }
        } else if h == 1 {
            if self.family == Family::B && !z && y + 1 == k {
                self.spec.ext[1]
            } else {
                self.spec.seam_right[usize::from(!z)]
            }
        } else {
            let joined = y >= k && y > 0;
            let horizontal = if joined {
                !z
            } else {
                z && (k == 1 || h + y <= d)
            };
            self.spec.ext[usize::from(!horizontal)]
        };
        word[Self::corner_index(delta)]
    }

    /// Data-coupling slot for a mixed-wall check (`h = 0, y >= k`).
    pub(super) fn wall(self, b: Basis, arm: usize, south: bool) -> usize {
        let (north, south_slot) = if b == Basis::Z {
            let (n, s, _) = self.spec.wall_z[arm];
            (n, s)
        } else {
            let (n, s, _) = self.spec.wall_x[arm];
            (n, s)
        };
        if south { south_slot } else { north }
    }

    /// Link CNOT slot for a mixed-wall check (`h = 0, y >= k`).
    pub(super) fn link(self, b: Basis, arm: usize, uncompute: bool) -> usize {
        if b == Basis::Z {
            self.spec.wall_z[arm].2 + 3 * usize::from(uncompute)
        } else {
            self.spec.wall_x[arm].2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_valid_word(w: [usize; 4], label: &str) {
        let mut seen = [false; 5];
        for s in w {
            assert!(s < 5, "{label}: slot {s} out of 0..5 in {w:?}");
            assert!(!seen[s], "{label}: duplicate slot {s} in {w:?}");
            seen[s] = true;
        }
    }

    #[test]
    fn rim_and_family_words_are_valid_five_slot_permutations() {
        for temporal in [Basis::X, Basis::Z] {
            for dir in [
                Direction::XPLUS,
                Direction::XMINUS,
                Direction::YPLUS,
                Direction::YMINUS,
            ] {
                for d in [3u32, 5, 7, 9] {
                    for h in -4..=0 {
                        for cv in [false, true] {
                            if let Some(w) = CapClock::host_rim_word(dir, temporal, d, h, cv) {
                                assert_valid_word(w, "host_rim_word");
                            }
                        }
                    }
                }
            }
        }
        for h in -3..=0 {
            for cv in [false, true] {
                let w = CapClock::opposed_d3_word(h, cv).expect("d=3 bridge covers -3..=0");
                assert_valid_word(w, "opposed_d3_word");
            }
        }
        for spec in [FAM_A, FAM_B] {
            for w in spec.seam.into_iter().chain(spec.seam_right).chain(spec.ext) {
                assert_valid_word(w, "FamilySpec");
            }
        }
    }

    #[test]
    fn opposed_cap_rim_widths_never_overlap_for_d_ge_5() {
        for temporal in [Basis::X, Basis::Z] {
            for (a, b) in [
                (Direction::XPLUS, Direction::XMINUS),
                (Direction::YPLUS, Direction::YMINUS),
            ] {
                let sum = CapClock::rim_width(a, temporal) + CapClock::rim_width(b, temporal);
                assert!(
                    sum <= 3,
                    "opposed rims ({a:?}, {b:?}, {temporal:?}) sum to {sum} > 3"
                );
            }
        }
    }
}
