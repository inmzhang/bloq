//! Release a site's or action's constraints when its controls are known.
//! Each unresolved control waits on just one missing source outcome. The
//! watch list uses source indices, so Boolean collection cannot stale it.

use std::collections::{BTreeMap, BTreeSet};

use bloq_utils::boolean::{BooleanResourceError, DecisionId};

use super::{AvailabilityKey, GuardedSurfaceSpace};
use crate::{Action, guarded::AvailabilityQuery};

#[derive(Clone, Copy)]
enum Control {
    Resolve(usize),
    Site([i32; 3], usize),
    Feedback(usize),
}

impl Control {
    fn target(
        self,
        space: &GuardedSurfaceSpace,
        actions: &[Action],
    ) -> (AvailabilityKey, DecisionId) {
        match self {
            Self::Resolve(index) => {
                let (position, root) = space.topology.resolves[index];
                (AvailabilityKey::Site(position.to_array()), root)
            }
            Self::Site(position, variant) => (
                AvailabilityKey::Site(position),
                space.local[&position][variant].guard,
            ),
            Self::Feedback(ordinal) => {
                let Action::Feedback {
                    condition: Some(condition),
                    ..
                } = &actions[ordinal]
                else {
                    unreachable!("only conditional actions have a watch")
                };
                (
                    AvailabilityKey::Feedback(ordinal),
                    space.topology.condition(condition),
                )
            }
        }
    }
}

#[derive(PartialEq, Eq)]
enum Progress {
    Waiting,
    // The first missing variant became available, but another still blocks the site.
    Advanced,
    Ready,
}

#[derive(Default)]
pub(super) struct ReadoutControls {
    watching: Vec<Vec<Control>>,
    // A selector and a structural variant can block the same coordinate.
    pub blocked: BTreeMap<AvailabilityKey, usize>,
    pub released: BTreeSet<AvailabilityKey>,
    pub resolved: BTreeSet<[i32; 3]>,
}

impl ReadoutControls {
    pub(super) fn new(
        space: &mut GuardedSurfaceSpace,
        actions: &[Action],
        query: &mut AvailabilityQuery,
    ) -> Result<Self, BooleanResourceError> {
        space.topology.diagram.charge(
            space.topology.variables.len()
                + space.topology.resolves.len()
                + space.local.len()
                + actions.len(),
        )?;
        let controls = (0..space.topology.resolves.len())
            .map(Control::Resolve)
            .chain(space.local.iter().filter_map(|(&position, variants)| {
                // A single local variant needs no structural choice. Selective
                // measurement bases are tracked separately by Resolve controls.
                (variants.len() > 1).then_some(Control::Site(position, 0))
            }))
            .chain(actions.iter().enumerate().filter_map(|(index, action)| {
                matches!(
                    action,
                    Action::Feedback {
                        condition: Some(_),
                        ..
                    }
                )
                .then_some(Control::Feedback(index))
            }))
            .collect::<Vec<_>>();
        let mut state = Self {
            watching: vec![Vec::new(); space.topology.variables.len()],
            ..Self::default()
        };
        for control in controls {
            let (key, progress) = state.track(space, actions, query, control)?;
            if progress != Progress::Ready {
                *state.blocked.entry(key).or_default() += 1;
            }
        }
        Ok(state)
    }

    fn track(
        &mut self,
        space: &mut GuardedSurfaceSpace,
        actions: &[Action],
        query: &mut AvailabilityQuery,
        mut control: Control,
    ) -> Result<(AvailabilityKey, Progress), BooleanResourceError> {
        let mut progress = Progress::Waiting;
        loop {
            space.topology.diagram.charge(1)?;
            let (key, guard) = control.target(space, actions);
            if let Some(variable) = query.blocker(guard, &mut space.topology.diagram)? {
                self.watching[variable].push(control);
                return Ok((key, progress));
            }
            match control {
                Control::Site(position, variant) if variant + 1 < space.local[&position].len() => {
                    progress = Progress::Advanced;
                    control = Control::Site(position, variant + 1);
                }
                Control::Resolve(_) => {
                    let AvailabilityKey::Site(position) = key else {
                        unreachable!()
                    };
                    self.resolved.insert(position);
                    return Ok((key, Progress::Ready));
                }
                _ => return Ok((key, Progress::Ready)),
            }
        }
    }

    /// Return whether the first unresolved guard of any control became
    /// available, preserving the planner's exact causal tier cutoff.
    pub(super) fn learn(
        &mut self,
        space: &mut GuardedSurfaceSpace,
        actions: &[Action],
        query: &mut AvailabilityQuery,
        learned: Vec<usize>,
    ) -> Result<bool, BooleanResourceError> {
        let mut unlocked = false;
        for variable in learned {
            for control in std::mem::take(&mut self.watching[variable]) {
                let (key, progress) = self.track(space, actions, query, control)?;
                unlocked |= progress != Progress::Waiting;
                if progress == Progress::Ready {
                    let count = self.blocked.get_mut(&key).expect("watched control");
                    *count -= 1;
                    if *count == 0 {
                        self.blocked.remove(&key);
                        self.released.insert(key);
                    }
                }
            }
        }
        Ok(unlocked)
    }

    /// The flat test oracle scans all source dependencies independently of
    /// watch lists, per-root memoization and decision-id generations.
    #[cfg(test)]
    pub(super) fn check_frontier(
        &self,
        space: &GuardedSurfaceSpace,
        actions: &[Action],
        known: &BTreeSet<String>,
    ) {
        let unavailable = |root: DecisionId| {
            let mut todo = vec![root];
            let mut seen = BTreeSet::new();
            while let Some(id) = todo.pop() {
                let Some(node) = space.topology.diagram.node(id) else {
                    continue;
                };
                if !seen.insert(id) {
                    continue;
                }
                match &space.topology.variables[node.variable] {
                    crate::GuardedVariable::Outcome(name) if !known.contains(name) => return true,
                    crate::GuardedVariable::Outcome(_) => {}
                    crate::GuardedVariable::Branch { condition, .. } => todo.push(*condition),
                }
                todo.extend([node.low, node.high]);
            }
            false
        };
        let mut blocked = BTreeMap::new();
        for &(position, root) in &space.topology.resolves {
            if unavailable(root) {
                blocked.insert(AvailabilityKey::Site(position.to_array()), 1);
            }
        }
        for (&position, variants) in &space.local {
            if variants.len() > 1 && variants.iter().any(|v| unavailable(v.guard)) {
                *blocked.entry(AvailabilityKey::Site(position)).or_default() += 1;
            }
        }
        for (ordinal, action) in actions.iter().enumerate() {
            if let Action::Feedback {
                condition: Some(condition),
                ..
            } = action
                && unavailable(space.topology.condition(condition))
            {
                blocked.insert(AvailabilityKey::Feedback(ordinal), 1);
            }
        }
        assert!(
            self.blocked == blocked,
            "watch list and full causal scan disagree"
        );
    }
}
