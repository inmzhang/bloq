//! Schedule parity fusion or cat growth on a wall star. The final mask
//! selects the X measurements whose product is the joined syndrome.

#[derive(Clone, Debug)]
pub(super) struct AncillaSchedule {
    pub preparation: Preparation,
    pub final_mask: u16,
    pub gates: Vec<Option<(usize, usize)>>,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Preparation {
    Cat { root: usize },
    ParityMeter,
}

impl AncillaSchedule {
    pub(super) fn reset_basis(&self, wire: usize) -> super::Basis {
        match self.preparation {
            Preparation::Cat { root } if wire == root => super::Basis::X,
            Preparation::Cat { .. } => super::Basis::Z,
            Preparation::ParityMeter => super::TwoArmCheck::ParityMeter.reset_basis(wire),
        }
    }

    /// A branch that leaves the cat has a deterministic Z flag on the
    /// CNOT target. The parity meter's Z record is random instead.
    pub(super) fn flags(&self, branches: usize) -> Vec<Option<usize>> {
        let mut flags = vec![None; branches];
        if let Preparation::Cat { root } = self.preparation {
            let mut active = 1 << root;
            for &(a, b) in self.gates.iter().flatten() {
                if active & (1 << b) != 0 {
                    flags[a.min(b)] = Some(b);
                }
                active ^= 1 << b;
            }
        }
        flags
    }
}

/// Place commuting meter couplings in the latest available slots, giving
/// arm 0 first choice. Data gates on the arm exclude its occupied slots.
pub(super) fn parity_meter(slots: &[Vec<usize>], count: usize) -> Option<AncillaSchedule> {
    let mut gates = vec![None; count];
    for &(arm, link) in super::TwoArmCheck::ParityMeter.cx() {
        let t = (0..count)
            .rev()
            .find(|&t| gates[t].is_none() && !slots[arm].contains(&t))?;
        gates[t] = Some((arm, link));
    }
    Some(AncillaSchedule {
        preparation: Preparation::ParityMeter,
        final_mask: 0b11,
        gates,
    })
}

pub(super) fn cat(slots: &[Vec<usize>], count: usize) -> Option<AncillaSchedule> {
    let center = slots.len();
    let all = (1u16 << (center + 1)) - 1;
    let busy: Vec<u16> = (0..count)
        .map(|tick| {
            slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.contains(&tick))
                .fold(0, |m, (i, _)| m | (1 << i))
        })
        .collect();
    // A branch may drive data while it is in the cat state. It leaves
    // through one uncompute and cannot rejoin the cat later in the round.
    struct Search<'a> {
        center: usize,
        all: u16,
        busy: &'a [u16],
        end: u16,
    }
    impl Search<'_> {
        fn visit(
            &self,
            tick: usize,
            active: u16,
            seen: u16,
            path: &mut Vec<Option<(usize, usize)>>,
        ) -> bool {
            if tick == self.busy.len() {
                return seen == self.all && active == self.end;
            }
            if self.busy[tick] & !active != 0
                || ((self.all ^ seen).count_ones()
                    + ((active | (self.all ^ seen)) & !self.end).count_ones())
                    as usize
                    > self.busy.len() - tick
            {
                return false;
            }
            for leaf in 0..self.center {
                if self.busy[tick] & (1 << leaf) != 0 {
                    continue;
                }
                for (a, b) in [(self.center, leaf), (leaf, self.center)] {
                    if active & (1 << a) == 0 || (seen & !active) & (1 << b) != 0 {
                        continue;
                    }
                    path.push(Some((a, b)));
                    if self.visit(tick + 1, active ^ (1 << b), seen | (1 << b), path) {
                        return true;
                    }
                    path.pop();
                }
            }
            path.push(None);
            if self.visit(tick + 1, active, seen, path) {
                return true;
            }
            path.pop();
            false
        }
    }
    let mut ends: Vec<_> = (1..=all)
        .flat_map(|mask| (0..=center).map(move |root| (root, mask)))
        .collect();
    ends.sort_by_key(|&(root, mask)| {
        (
            mask.count_ones(),
            (0..center)
                .filter(|&i| mask & (1 << i) != 0 && slots[i].len() == 2)
                .count(),
            root != center,
            mask & (1 << center) == 0,
            mask,
            root,
        )
    });
    for (root, final_mask) in ends {
        let mut gates = Vec::new();
        if (Search {
            center,
            all,
            busy: &busy,
            end: final_mask,
        })
        .visit(0, 1 << root, 1 << root, &mut gates)
        {
            return Some(AncillaSchedule {
                preparation: Preparation::Cat { root },
                final_mask,
                gates,
            });
        }
    }
    None
}
