//! Correlation surfaces composed over Boolean-valued Pauli coefficients.
//!
//! Each local tensor contributes its two-arm alternatives once. Compatible
//! instances reuse their definition's relation after internal seam reduction;
//! parent composition closes the connecting seams. Coefficients retain shared
//! Boolean ancestry throughout, including products of independent selectors.

#[cfg(test)]
mod component_tests;
mod controls;
mod frame_lifts;
#[cfg(test)]
mod frontier_tests;
mod native_gauges;
#[cfg(test)]
mod native_tests;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use bloq_utils::boolean::{
    BooleanOp, BooleanResourceError, BooleanRow, BooleanRowSpace, DECISION_FALSE as ZERO,
    DECISION_TRUE as ONE, DecisionId, eliminate_boolean_rows, reduce_boolean_rows,
};
use glam::IVec3;

use controls::ReadoutControls;
use frame_lifts::TerminalReadouts;
use native_gauges::{ConstantReadoutBasis, NativeGauge};

use super::guarded_readouts::{GuardedReadoutPlan, LocalArm, LocalTopology};
use super::runtime_basis::authored_boundary_columns;
use super::{NodeKind, ZXGraph};
use crate::{
    Action, BlockGraphError, GuardedTopology, MaterializedModuleSite, MeasureTarget,
    MeasurementObservable, ModuleCertificationLimits, Pauli, PauliBasis, StabilizerError,
};

fn spatial_axes(source: &crate::BlockGraph) -> [usize; 2] {
    let mut axes = [0, 1];
    if let Some((x, y, _)) = source.spans() {
        let spans = [x, y];
        axes.sort_by_key(|&axis| {
            (
                std::cmp::Reverse(i64::from(*spans[axis].end()) - i64::from(*spans[axis].start())),
                axis,
            )
        });
    }
    axes
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum SurfaceColumn {
    /// Independent support of a site with no incident pipe in an active variant.
    Node([i32; 3]),
    /// A directed half-edge in its source node's native Pauli frame.
    Edge([i32; 3], [i32; 3]),
}

impl SurfaceColumn {
    pub(super) fn source_position(self) -> [i32; 3] {
        match self {
            Self::Node(position) | Self::Edge(position, _) => position,
        }
    }

    fn of_zx_edge(zx: &ZXGraph, edge: &super::ZXEdge) -> Self {
        Self::Edge(
            zx.nodes()[edge.n1].pos.to_array(),
            zx.nodes()[edge.n2].pos.to_array(),
        )
    }

    /// The ZX column id, and whether its directed Hadamard frame swaps X and Z.
    fn zx_column(self, zx: &ZXGraph) -> Option<(usize, bool)> {
        let node = |position| zx.node_at(IVec3::from_array(position)).map(|node| node.id);
        match self {
            Self::Node(position) => Some((node(position)?, false)),
            Self::Edge(source, target) => {
                let (source, target) = (node(source)?, node(target)?);
                let edge = zx.edge_between(source, target)?;
                Some((edge.id, edge.hadamard && source > target))
            }
        }
    }
}

/// Exact equality coordinates, with queries and physical ownership in the
/// original half-edge namespace. An empty map is the unreduced representation.
#[derive(Debug, Clone, Default)]
pub(super) struct SurfaceCoordinates {
    aliases: Vec<Option<usize>>,
}

impl SurfaceCoordinates {
    pub(super) fn new(aliases: Vec<Option<usize>>) -> Self {
        Self { aliases }
    }

    pub(super) fn bit(&self, original: usize) -> Option<usize> {
        self.aliases
            .get(original)
            .copied()
            .unwrap_or(Some(original))
    }

    pub(super) fn get(&self, row: &BooleanRow, original: usize) -> DecisionId {
        self.bit(original).map_or(ZERO, |bit| row.get(bit))
    }

    /// Original bits per coordinate; coordinates without originals weigh one.
    fn support_weights(
        &self,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Vec<usize>, BooleanResourceError> {
        diagram.charge(self.aliases.len().saturating_mul(2))?;
        let mut weights = vec![0; self.aliases.len()];
        for &coordinate in self.aliases.iter().flatten() {
            weights[coordinate] += 1;
        }
        for weight in &mut weights {
            *weight = (*weight).max(1);
        }
        Ok(weights)
    }

    #[cfg(test)]
    fn expand(&self, row: &BooleanRow) -> BooleanRow {
        if self.aliases.is_empty() {
            return row.clone();
        }
        let mut sources = vec![Vec::new(); self.aliases.len()];
        for (original, &coordinate) in self.aliases.iter().enumerate() {
            if let Some(coordinate) = coordinate {
                sources[coordinate].push(original);
            }
        }
        let mut terms = row
            .terms()
            .iter()
            .flat_map(|&(coordinate, value)| match sources.get(coordinate) {
                Some(originals) => originals
                    .iter()
                    .map(|&original| (original, value))
                    .collect(),
                None => vec![(coordinate, value)],
            })
            .collect::<Vec<_>>();
        terms.sort_unstable_by_key(|&(column, _)| column);
        BooleanRow::from_terms(row.active, terms)
    }
}

fn resolve_alias(
    aliases: &mut [Option<usize>],
    original: usize,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<Option<usize>, BooleanResourceError> {
    let mut column = original;
    let root = loop {
        diagram.charge(1)?;
        match aliases[column] {
            None => break None,
            Some(next) if next == column => break Some(column),
            Some(next) => column = next,
        }
    };
    let mut column = original;
    while aliases[column] != root {
        diagram.charge(1)?;
        let next = aliases[column].expect("a nonterminal alias has a parent");
        aliases[column] = root;
        column = next;
    }
    Ok(root)
}

#[derive(Debug, Clone)]
pub(crate) struct SurfaceTopology {
    pub guard: DecisionId,
    pub zx: Arc<ZXGraph>,
    pub node: usize,
}

struct FixedRelation {
    coordinates: SurfaceCoordinates,
    rows: Vec<BooleanRow>,
}

/// One factored, complete module correlation space. No row-space product is
/// formed for combinations of choices in different regions or child modules.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct GuardedSurfaceSpace {
    pub topology: GuardedTopology,
    pub(crate) columns: BTreeMap<SurfaceColumn, usize>,
    pub(crate) local: BTreeMap<[i32; 3], Vec<SurfaceTopology>>,
    pub(crate) rows: Vec<BooleanRow>,
    pub(super) coordinates: SurfaceCoordinates,
    // Keep the validated original projection only until readout planning consumes it.
    representative_zx: Option<(Arc<crate::BlockGraph>, Arc<ZXGraph>)>,
    surfaces: Vec<GuardedSurface>,
    limits: ModuleCertificationLimits,
    module_sites: BTreeMap<[i32; 3], usize>,
    next_readout_collection: usize,
    native_gauges: Option<Vec<NativeGauge>>,
}

// Reclamation stays finite when callers raise or disable the witness quota.
const READOUT_COLLECTION_TARGET: usize = 525_000;

fn next_readout_collection(retained: usize, limit: usize) -> usize {
    let growth = (READOUT_COLLECTION_TARGET / 4).max(retained / 4);
    retained
        .saturating_add(growth)
        .max(READOUT_COLLECTION_TARGET)
        .min(limit)
}

#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuardedSurfaceKind {
    Readout {
        name: String,
        folds: Vec<(String, DecisionId)>,
    },
    LogicalReadout,
    OutputFrame {
        port: IVec3,
        basis: PauliBasis,
        /// Later output-frame bits in this row's triangular correction equation.
        /// Each guard includes this row's activation; absent axes remain zero.
        folds: Vec<(IVec3, PauliBasis, DecisionId)>,
    },
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct GuardedSurface {
    pub kind: GuardedSurfaceKind,
    /// Conditions already include the corresponding source feedback expression.
    pub feedbacks: Vec<(u32, DecisionId)>,
    pub(super) row: BooleanRow,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum AvailabilityKey {
    Site([i32; 3]),
    Feedback(usize),
}

struct ModuleScope<'a> {
    parent: Option<usize>,
    depth: usize,
    path: &'a str,
    children: BTreeMap<&'a str, usize>,
}

struct ModuleScopes<'a> {
    nodes: Vec<ModuleScope<'a>>,
}

impl<'a> ModuleScopes<'a> {
    fn new() -> Self {
        Self {
            nodes: vec![ModuleScope {
                parent: None,
                depth: 0,
                path: "",
                children: BTreeMap::new(),
            }],
        }
    }

    fn insert(&mut self, path: &'a str) -> usize {
        let mut owner = 0;
        if path.is_empty() {
            return owner;
        }
        let mut end = 0;
        for component in path.split("__") {
            end += component.len();
            owner = if let Some(&child) = self.nodes[owner].children.get(component) {
                child
            } else {
                let child = self.nodes.len();
                let depth = self.nodes[owner].depth + 1;
                self.nodes.push(ModuleScope {
                    parent: Some(owner),
                    depth,
                    path: &path[..end],
                    children: BTreeMap::new(),
                });
                self.nodes[owner].children.insert(component, child);
                child
            };
            end += 2;
        }
        owner
    }

    fn common_ancestor(&self, mut left: usize, mut right: usize) -> usize {
        if left == 0 || right == 0 {
            return 0;
        }
        while self.nodes[left].depth > self.nodes[right].depth {
            left = self.nodes[left]
                .parent
                .expect("non-root scope has a parent");
        }
        while self.nodes[right].depth > self.nodes[left].depth {
            right = self.nodes[right]
                .parent
                .expect("non-root scope has a parent");
        }
        while left != right {
            left = self.nodes[left]
                .parent
                .expect("distinct peers are non-root");
            right = self.nodes[right]
                .parent
                .expect("distinct peers are non-root");
        }
        left
    }

    fn lexical_order(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.nodes.len());
        let mut pending = vec![0];
        while let Some(scope) = pending.pop() {
            order.push(scope);
            pending.extend(self.nodes[scope].children.values().rev().copied());
        }
        order
    }
}

#[derive(Default)]
struct GuardedPivots {
    rows: BooleanRowSpace,
    owners: BTreeMap<usize, usize>,
}

struct ColumnTiming {
    column: usize,
    original: usize,
    guards: Vec<DecisionId>,
}

// Maximum completion time, then the first original column attaining that time.
type ColumnTime = (i64, std::cmp::Reverse<usize>);

struct ReadoutTiming {
    columns: Vec<ColumnTime>,
    base_columns: Vec<ColumnTime>,
    fixed_columns: Vec<ColumnTime>,
    raised: Vec<usize>,
    variables: Vec<i64>,
    outcomes: HashMap<String, (Option<usize>, usize)>,
    branches: Vec<(usize, DecisionId)>,
    pending: Vec<ColumnTiming>,
    // An injective frontier never chooses between witnesses using column
    // priorities. Time only the support of actual readout candidates.
    deferred: crate::FxHashMap<usize, Vec<DecisionId>>,
    domain: DecisionId,
    generation: u64,
    constrained: crate::FxHashMap<DecisionId, DecisionId>,
    decisions: crate::FxHashMap<DecisionId, i64>,
}

impl ReadoutTiming {
    fn new(columns: Vec<i64>, variables: Vec<i64>, domain: DecisionId, generation: u64) -> Self {
        let columns = columns
            .into_iter()
            .enumerate()
            .map(|(column, time)| (time, std::cmp::Reverse(column)))
            .collect::<Vec<_>>();
        Self {
            base_columns: columns.clone(),
            fixed_columns: columns.clone(),
            columns,
            raised: Vec::new(),
            variables,
            outcomes: HashMap::new(),
            branches: Vec::new(),
            pending: Vec::new(),
            deferred: crate::FxHashMap::default(),
            domain,
            generation,
            constrained: crate::FxHashMap::default(),
            decisions: crate::FxHashMap::default(),
        }
    }

    fn refresh(
        &mut self,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        debug_assert_eq!(self.generation, diagram.generation());
        diagram.charge(self.raised.len() + self.branches.len() + self.pending.len())?;
        for column in self.raised.drain(..) {
            self.columns[column] = self.base_columns[column];
        }
        let mut remaining = 0;
        for index in 0..self.branches.len() {
            let (variable, condition) = self.branches[index];
            let time = self.decision(condition, diagram)?;
            self.variables[variable] = time;
            if time == i64::MAX {
                self.branches[remaining] = (variable, condition);
                remaining += 1;
            }
        }
        self.branches.truncate(remaining);
        let mut pending = std::mem::take(&mut self.pending);
        let mut remaining = 0;
        let mut previous = None;
        for index in 0..pending.len() {
            let column = pending[index].column;
            // Profiles stay grouped by class, including after finite ones retire.
            if previous != Some(column) {
                self.base_columns[column] = self.fixed_columns[column];
                previous = Some(column);
            }
            let mut time = i64::MIN;
            diagram.charge(pending[index].guards.len())?;
            for &guard in &pending[index].guards {
                time = time.max(self.decision(guard, diagram)?);
            }
            let priority = (time, std::cmp::Reverse(pending[index].original));
            self.base_columns[column] = self.base_columns[column].max(priority);
            self.columns[column] = self.base_columns[column];
            if time == i64::MAX {
                pending.swap(index, remaining);
                remaining += 1;
            } else {
                self.fixed_columns[column] = self.fixed_columns[column].max(priority);
            }
        }
        pending.truncate(remaining);
        self.pending = pending;
        Ok(())
    }

    fn learn<'a>(
        &mut self,
        outcomes: impl IntoIterator<Item = (&'a str, i64)>,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        debug_assert_eq!(self.generation, diagram.generation());
        for (name, time) in outcomes {
            diagram.charge(1)?;
            let (variable, column) = self.outcomes[name];
            if let Some(variable) = variable {
                self.variables[variable] = time;
            }
            let priority = (time, std::cmp::Reverse(column));
            self.base_columns[column] = priority;
            self.fixed_columns[column] = priority;
            self.columns[column] = priority;
        }
        // Finite times depend only on outcomes whose fixed times are already known.
        diagram.charge(self.decisions.len())?;
        self.decisions.retain(|_, time| *time != i64::MAX);
        Ok(())
    }

    fn decision(
        &mut self,
        root: DecisionId,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<i64, BooleanResourceError> {
        debug_assert_eq!(self.generation, diagram.generation());
        diagram.charge(1)?;
        if root == ZERO || root == ONE {
            return Ok(i64::MIN);
        }
        let root = if let Some(&constrained) = self.constrained.get(&root) {
            constrained
        } else {
            let constrained = diagram.constrain(root, self.domain)?;
            self.constrained.insert(root, constrained);
            constrained
        };
        let cached = |values: &crate::FxHashMap<DecisionId, i64>, root: DecisionId| {
            if root == ZERO || root == ONE {
                Some(i64::MIN)
            } else {
                values.get(&root).copied()
            }
        };
        if let Some(time) = cached(&self.decisions, root) {
            return Ok(time);
        }
        let mut pending = vec![root];
        while let Some(&current) = pending.last() {
            diagram.charge(1)?;
            if cached(&self.decisions, current).is_some() {
                pending.pop();
                continue;
            }
            let node = diagram.node(current).expect("nonconstant decision exists");
            if let Some(child) = [node.low, node.high]
                .into_iter()
                .find(|&child| cached(&self.decisions, child).is_none())
            {
                pending.push(child);
                continue;
            }
            let time = self.variables[node.variable]
                .max(cached(&self.decisions, node.low).expect("child visited"))
                .max(cached(&self.decisions, node.high).expect("child visited"));
            self.decisions.insert(current, time);
            pending.pop();
        }
        Ok(self.decisions[&root])
    }

    /// Control time of a reachable row and its columns with live coefficients.
    fn controls(
        &mut self,
        row: &BooleanRow,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Option<(i64, Vec<usize>)>, BooleanResourceError> {
        let care = diagram.apply(BooleanOp::And, row.active, self.domain)?;
        if care == ZERO {
            return Ok(None);
        }
        let mut control = self.decision(row.active, diagram)?;
        let mut columns = Vec::new();
        diagram.charge(row.terms().len())?;
        for &(column, value) in row.terms() {
            // Activation is already timed; its live product determines each active coefficient.
            let value = diagram.apply(BooleanOp::And, value, care)?;
            if value == ZERO {
                continue;
            }
            control = control.max(self.decision(value, diagram)?);
            columns.push(column);
        }
        Ok(Some((control, columns)))
    }

    fn include(
        &mut self,
        row: &BooleanRow,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        let Some((control, columns)) = self.controls(row, diagram)? else {
            return Ok(());
        };
        // Choosing a guarded row requires its coefficient controls even when
        // another term in that same row has a constant coefficient.
        diagram.charge(columns.len())?;
        for column in columns {
            let priority = (control, std::cmp::Reverse(column));
            if priority > self.columns[column] && self.columns[column] == self.base_columns[column]
            {
                self.raised.push(column);
            }
            self.columns[column] = self.columns[column].max(priority);
        }
        Ok(())
    }

    fn row(
        &mut self,
        row: &BooleanRow,
        own: usize,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<i64, BooleanResourceError> {
        let Some((control, columns)) = self.controls(row, diagram)? else {
            return Ok(i64::MIN);
        };
        let mut time = control;
        for column in columns.into_iter().filter(|&column| column != own) {
            time = time.max(self.columns[column].0);
            if let Some(guards) = self.deferred.remove(&column) {
                diagram.charge(guards.len())?;
                let mut bound = i64::MIN;
                for &guard in &guards {
                    bound = bound.max(self.decision(guard, diagram)?);
                }
                if bound == i64::MAX {
                    self.deferred.insert(column, guards);
                } else {
                    self.columns[column].0 = self.columns[column].0.max(bound);
                }
                time = time.max(bound);
            }
        }
        Ok(time)
    }
}

impl GuardedPivots {
    /// Reduce a newly available module equation only against the live named
    /// frontier. Previously accepted names are right-hand sides, so no pivot
    /// operation here can change their definition.
    fn insert_named(
        &mut self,
        mut row: BooleanRow,
        first: usize,
        unknown: &[bool],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        self.project(&mut row, diagram)?;
        let terms = GuardedSurfaceSpace::named_terms(&row, first, first + unknown.len());
        diagram.charge(terms.len())?;
        let columns = terms
            .iter()
            .filter_map(|&(column, _)| unknown[column - first].then_some(column))
            .collect::<Vec<_>>();
        let (residual, _) = self.insert_residual::<true>(row, columns.into_iter(), diagram)?;
        debug_assert_eq!(
            residual.active, ZERO,
            "certified named projection lost rank"
        );
        Ok(())
    }

    /// Insert a row already reduced against the existing pivots on their
    /// activation. New pivot pieces are disjoint from the existing owner.
    /// Availability pivots require `REDUCE_ABOVE` because their columns are
    /// later released; accepted readouts only substitute into future rows.
    fn insert_residual<const REDUCE_ABOVE: bool>(
        &mut self,
        mut row: BooleanRow,
        columns: impl Iterator<Item = usize>,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(BooleanRow, Vec<(usize, DecisionId)>), BooleanResourceError> {
        let mut added = Vec::new();
        for column in columns {
            diagram.charge(1)?;
            let selected = diagram.apply(BooleanOp::And, row.active, row.get(column))?;
            if selected == ZERO {
                continue;
            }
            let mut pivot = BooleanRow::new(selected);
            pivot.xor_scaled(&row, selected, diagram)?;
            let owner = self.owners.get(&column).copied();
            let previous = owner
                .map(|owner| self.rows.take(owner, diagram))
                .transpose()?
                .flatten();
            if REDUCE_ABOVE {
                self.rows.reduce_column(column, &pivot, diagram)?;
            }
            if let Some(mut previous) = previous {
                previous.xor_scaled(&pivot, ONE, diagram)?;
                previous.active = diagram.apply(BooleanOp::Or, previous.active, selected)?;
                self.rows.replace(
                    owner.expect("a previous row is taken only from an existing owner"),
                    previous,
                    diagram,
                )?;
            } else {
                let owner = self
                    .rows
                    .insert_indexed(pivot, diagram)?
                    .expect("selected pivot is active and has nonzero support");
                self.owners.insert(column, owner);
            }
            added.push((column, selected));
            let absent = diagram.negate(selected)?;
            row.active = diagram.apply(BooleanOp::And, row.active, absent)?;
        }
        Ok((row, added))
    }

    fn project(
        &self,
        row: &mut BooleanRow,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(), BooleanResourceError> {
        diagram.charge(row.terms().len())?;
        // Forward-echelon rows can contain later pivots. Clearing an earlier
        // pivot may introduce one that was absent from the original support.
        // Resume on the changed support, rather than visiting every pivot in
        // the enclosing graph for each sparse local row.
        let mut after = None;
        loop {
            diagram.charge(row.terms().len().max(1).ilog2() as usize + 1)?;
            let start = after.map_or(0, |last| {
                row.terms().partition_point(|&(column, _)| column <= last)
            });
            let mut selected = None;
            for &(column, value) in &row.terms()[start..] {
                diagram.charge(1)?;
                if let Some(&owner) = self.owners.get(&column) {
                    selected = Some((column, value, owner));
                    break;
                }
            }
            let Some((column, value, owner)) = selected else {
                break;
            };
            let factor = diagram.apply(BooleanOp::And, row.active, value)?;
            row.xor_scaled(
                self.rows
                    .row(owner)
                    .expect("pivot owners retain their indexed rows"),
                factor,
                diagram,
            )?;
            after = Some(column);
        }
        Ok(())
    }
}

struct GuardedAvailability {
    pivots: GuardedPivots,
    groups: BTreeMap<AvailabilityKey, Vec<usize>>,
    active: BTreeSet<usize>,
    auxiliary_start: usize,
}

impl GuardedAvailability {
    fn new(
        mut rows: Vec<BooleanRow>,
        constraints: &[(AvailabilityKey, Vec<(usize, DecisionId)>)],
        auxiliary_start: usize,
        weights: &[usize],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<(Self, BooleanRowSpace), BooleanResourceError> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        let mut columns = HashMap::<usize, Vec<_>>::new();
        diagram.charge(constraints.len())?;
        for (index, (key, terms)) in constraints.iter().enumerate() {
            let tag = auxiliary_start + index;
            groups.entry(*key).or_default().push(tag);
            diagram.charge(terms.len())?;
            for &(column, guard) in terms {
                columns.entry(column).or_default().push((tag, guard));
            }
        }
        for row in &mut rows {
            diagram.charge(row.terms().len())?;
            let mut tags = BTreeMap::new();
            for &(column, coefficient) in row.terms() {
                if let Some(aliases) = columns.get(&column) {
                    diagram.charge(aliases.len())?;
                    for &(tag, guard) in aliases {
                        let value = tags.entry(tag).or_insert(ZERO);
                        let term = diagram.apply(BooleanOp::And, guard, coefficient)?;
                        *value = diagram.apply(BooleanOp::Xor, *value, term)?;
                    }
                }
            }
            for (tag, coefficient) in tags {
                row.set(tag, coefficient);
            }
        }
        let mut remaining = BooleanRowSpace::new(rows, diagram)?;
        let mut pivots = GuardedPivots::default();
        let active =
            (auxiliary_start..auxiliary_start + constraints.len()).collect::<BTreeSet<_>>();
        for &column in &active {
            let pivot =
                remaining.eliminate_column_when_sparse_weighted(column, ONE, weights, diagram)?;
            if pivot.active != ZERO {
                pivots.rows.reduce_column(column, &pivot, diagram)?;
                let owner = pivots
                    .rows
                    .insert_indexed(pivot, diagram)?
                    .expect("active elimination pivot retains its column");
                pivots.owners.insert(column, owner);
            }
        }
        let rows = remaining.into_rows(diagram)?;
        let mut available = BooleanRowSpace::default();
        for mut row in rows {
            row.truncate_columns(auxiliary_start);
            let active = row.active;
            diagram.charge(row.terms().len())?;
            row.map_coefficients(|value| diagram.apply(BooleanOp::And, active, value))?;
            if !row.terms().is_empty() {
                available.push(row, diagram)?;
            }
        }
        Ok((
            Self {
                pivots,
                groups,
                active,
                auxiliary_start,
            },
            available,
        ))
    }

    fn release(
        &mut self,
        keys: impl IntoIterator<Item = AvailabilityKey>,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
        mut released: impl FnMut(
            BooleanRow,
            &mut bloq_utils::boolean::BooleanDecisionDiagram,
        ) -> Result<(), BooleanResourceError>,
    ) -> Result<(), BooleanResourceError> {
        for key in keys {
            diagram.charge(1)?;
            let Some(columns) = self.groups.remove(&key) else {
                continue;
            };
            for column in columns {
                self.active.remove(&column);
                let row = self
                    .pivots
                    .owners
                    .remove(&column)
                    .map(|owner| self.pivots.rows.take(owner, diagram))
                    .transpose()?
                    .flatten();
                self.pivots.rows.erase_column(column, diagram)?;
                let Some(mut row) = row else {
                    continue;
                };
                row.set(column, ZERO);
                diagram.charge(row.terms().len())?;
                let columns = row
                    .terms()
                    .iter()
                    .filter_map(|&(column, _)| self.active.contains(&column).then_some(column))
                    .collect::<Vec<_>>();
                let (mut row, _) =
                    self.pivots
                        .insert_residual::<true>(row, columns.into_iter(), diagram)?;
                if row.active != ZERO {
                    row.truncate_columns(self.auxiliary_start);
                    let active = row.active;
                    diagram.charge(row.terms().len())?;
                    row.map_coefficients(|value| diagram.apply(BooleanOp::And, active, value))?;
                    if !row.terms().is_empty() {
                        released(row, diagram)?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl GuardedSurface {
    /// Predicate under which this surface supplies a correlation row.
    /// A false output-axis predicate requires no readout or decoder solve.
    pub fn activation(&self) -> DecisionId {
        self.row.active
    }

    pub(super) fn decisions_mut(&mut self) -> impl Iterator<Item = &mut DecisionId> {
        let (readouts, outputs) = match &mut self.kind {
            GuardedSurfaceKind::Readout { folds, .. } => (Some(folds), None),
            GuardedSurfaceKind::OutputFrame { folds, .. } => (None, Some(folds)),
            GuardedSurfaceKind::LogicalReadout => (None, None),
        };
        self.row
            .decisions_mut()
            .chain(self.feedbacks.iter_mut().map(|(_, root)| root))
            .chain(readouts.into_iter().flatten().map(|(_, root)| root))
            .chain(outputs.into_iter().flatten().map(|(_, _, root)| root))
    }
}

impl GuardedSurfaceSpace {
    /// Relation rows without the per-site inputs that only readout planning uses.
    pub(crate) fn relation_view(&self) -> Self {
        Self {
            topology: self.topology.clone(),
            columns: self.columns.clone(),
            local: BTreeMap::new(),
            rows: self.rows.clone(),
            coordinates: self.coordinates.clone(),
            representative_zx: None,
            surfaces: Vec::new(),
            limits: self.limits,
            module_sites: BTreeMap::new(),
            next_readout_collection: self.next_readout_collection,
            native_gauges: None,
        }
    }

    /// Builds a factored Boolean row space for one guarded topology.
    ///
    /// # Errors
    ///
    /// Returns an error if local geometry, Boolean work, or configured limits fail.
    ///
    /// # Panics
    ///
    /// Panics if validated topology metadata references a missing local column.
    pub fn new(
        topology: GuardedTopology,
        sites: &HashMap<IVec3, MaterializedModuleSite>,
        limits: ModuleCertificationLimits,
    ) -> Result<Self, BlockGraphError> {
        Self::build::<true>(topology, sites, limits, &HashMap::new())
    }

    /// `REDUCE = false` keeps the unreduced seam closure as a test oracle.
    pub(crate) fn build<const REDUCE: bool>(
        mut topology: GuardedTopology,
        sites: &HashMap<IVec3, MaterializedModuleSite>,
        limits: ModuleCertificationLimits,
        relations: &HashMap<String, Arc<crate::summary::relations::ModuleRelations>>,
    ) -> Result<Self, BlockGraphError> {
        crate::CancellationToken::checkpoint()?;
        // Intern components once, including empty ancestors. Numeric parents
        // avoid cloning and comparing every shared prefix during composition.
        let mut scopes = ModuleScopes::new();
        let owners = topology
            .sites
            .keys()
            .map(|&position| {
                let path = sites
                    .get(&IVec3::from_array(position))
                    .map_or("", |site| site.instance_path.as_str());
                (position, scopes.insert(path))
            })
            .collect::<BTreeMap<_, _>>();
        // A source block has at most six incident directions. Most compilations
        // fit the limit even under this allocation-free global upper bound.
        let upper_bound = topology.sites.values().fold(0usize, |sum, variants| {
            sum.saturating_add(variants.len().saturating_mul(6).saturating_add(1))
        });
        if upper_bound > limits.max_local_columns {
            let mut dimensions = vec![0usize; scopes.nodes.len()];
            for (&position, variants) in &topology.sites {
                let neighbors = variants
                    .iter()
                    .flat_map(|variant| {
                        variant
                            .graph
                            .neighbors(IVec3::from_array(position))
                            .into_iter()
                            .map(|block| block.pos().to_array())
                    })
                    .collect::<BTreeSet<_>>();
                let observed = &mut dimensions[owners[&position]];
                *observed += neighbors.len()
                    + usize::from(variants.iter().any(|variant| {
                        variant
                            .graph
                            .neighbors(IVec3::from_array(position))
                            .is_empty()
                    }));
                if *observed > limits.max_local_columns {
                    return Err(StabilizerError::ResourceLimited {
                        phase: "local ZX columns",
                        observed: *observed,
                        limit: limits.max_local_columns,
                    }
                    .into());
                }
            }
        }
        // Keep authored instance boundaries after consuming the local ZX views.
        // Instance ids are local to this source plan; they never identify equal
        // physical owners in different instances.
        let mut modules = HashMap::new();
        let module_sites = topology
            .sites
            .keys()
            .map(|&position| {
                let next = modules.len();
                (position, *modules.entry(owners[&position]).or_insert(next))
            })
            .collect();
        let mut columns = BTreeMap::new();
        let mut groups = vec![Vec::<BooleanRow>::new(); scopes.nodes.len()];
        let mut seams = vec![BTreeMap::new(); scopes.nodes.len()];
        // Unchanged sites borrow the same full projection. The full and
        // neighborhood converters both order nodes by their anchor position,
        // so the directed Hadamard frame at the center is identical.
        let representative = topology.project(ONE)?;
        let reference_zx = Arc::new(ZXGraph::from_validated_projection(&representative)?);
        let mut local = BTreeMap::new();
        for (&position, variants) in &topology.sites {
            crate::CancellationToken::checkpoint()?;
            let owner = owners[&position];
            let mut tensors = BTreeMap::<Vec<(usize, DecisionId)>, DecisionId>::new();
            let mut local_variants = Vec::new();
            let mut local_keys = HashMap::new();
            for variant in variants {
                let zx = if Arc::ptr_eq(&variant.graph, &representative) {
                    Arc::clone(&reference_zx)
                } else {
                    Arc::new(ZXGraph::from_local_block_neighborhood(
                        &variant.graph,
                        IVec3::from_array(position),
                    )?)
                };
                let node = *zx
                    .node_at(IVec3::from_array(position))
                    .expect("local variant includes its block");
                for terms in zx.local_stabilizer_flow_supports_for_node_kind(node.id, node.kind) {
                    let mut row = BooleanRow::default();
                    for (column, mut pauli) in terms {
                        let key = if column < zx.nodes().len() {
                            if zx.neighbor_edges(node.id).next().is_some() {
                                continue;
                            }
                            SurfaceColumn::Node(position)
                        } else {
                            let edge = &zx.edges()[column - zx.nodes().len()];
                            debug_assert_eq!(edge.n1, node.id);
                            if edge.hadamard && edge.n1 > edge.n2 {
                                pauli = pauli.flip();
                            }
                            SurfaceColumn::Edge(position, zx.nodes()[edge.n2].pos.to_array())
                        };
                        let next = columns.len();
                        let column = *columns.entry(key).or_insert(next);
                        for (index, axis) in [Pauli::X, Pauli::Z].into_iter().enumerate() {
                            if pauli & axis {
                                row.set(2 * column + index, ONE);
                            }
                        }
                    }
                    let active = tensors.entry(row.into_terms()).or_insert(ZERO);
                    *active = topology
                        .diagram
                        .apply(BooleanOp::Or, *active, variant.guard)?;
                }
                for (neighbor, edge_id) in zx.neighbor_edges(node.id) {
                    let other = zx.nodes()[neighbor].pos.to_array();
                    if position >= other {
                        continue;
                    }
                    let parent = scopes.common_ancestor(owner, owners[&other]);
                    let hadamard = seams[parent].entry((position, other)).or_insert(ZERO);
                    if zx.edge_by_id(edge_id).hadamard {
                        *hadamard =
                            topology
                                .diagram
                                .apply(BooleanOp::Or, *hadamard, variant.guard)?;
                    }
                }
                let mut neighbors = zx
                    .neighbor_edges(node.id)
                    .map(|(neighbor, edge)| {
                        (
                            zx.nodes()[neighbor].pos.to_array(),
                            zx.edge_by_id(edge).hadamard,
                            {
                                let (a, b) = zx.physical_edge_ends(zx.edge_by_id(edge));
                                (a.to_array(), b.to_array())
                            },
                        )
                    })
                    .collect::<Vec<_>>();
                neighbors.sort_unstable();
                let key = (node.kind, node.role, neighbors);
                if let Some(&index) = local_keys.get(&key) {
                    let previous: &mut SurfaceTopology = &mut local_variants[index];
                    previous.guard =
                        topology
                            .diagram
                            .apply(BooleanOp::Or, previous.guard, variant.guard)?;
                } else {
                    local_keys.insert(key, local_variants.len());
                    local_variants.push(SurfaceTopology {
                        guard: variant.guard,
                        zx,
                        node: node.id,
                    });
                }
            }
            if local_variants.iter().any(|variant: &SurfaceTopology| {
                variant.zx.neighbor_edges(variant.node).next().is_none()
            }) {
                let next = columns.len();
                columns.entry(SurfaceColumn::Node(position)).or_insert(next);
            }
            groups[owner].extend(
                tensors
                    .into_iter()
                    .map(|(bits, active)| BooleanRow::from_terms(active, bits)),
            );
            local.insert(position, local_variants);
        }
        // Keep source tensor and seam row priority. Readout reduction sweeps
        // physical columns latest layer first, so a named readout keeps later
        // support only when no earlier witness exists: it is not read through a
        // later unnamed record, such as a repeated merge between the same
        // patches. Within a layer it sweeps along the longer spatial extent.
        topology.diagram.charge(upper_bound)?;
        let axes = spatial_axes(&topology.source);
        topology.diagram.charge(
            columns
                .len()
                .saturating_mul(columns.len().max(1).ilog2() as usize + 1),
        )?;
        let mut ordered = columns.iter_mut().collect::<Vec<_>>();
        ordered.sort_unstable_by_key(|(key, old)| {
            let position = key.source_position();
            (
                std::cmp::Reverse(position[2]),
                axes.map(|axis| position[axis]),
                **old,
            )
        });
        let mut remap = vec![0; ordered.len()];
        for (new, (_, old)) in ordered.into_iter().enumerate() {
            remap[*old] = new;
            *old = new;
        }
        let mut scope_order = scopes.lexical_order();
        for &scope in &scope_order {
            for row in &mut groups[scope] {
                let count = row.terms().len();
                topology
                    .diagram
                    .charge(count.saturating_mul(count.max(1).ilog2() as usize + 1))?;
                let active = row.active;
                let mut terms = std::mem::take(row).into_terms();
                for (column, _) in &mut terms {
                    *column = 2 * remap[*column / 2] + *column % 2;
                }
                terms.sort_unstable_by_key(|&(column, _)| column);
                *row = BooleanRow::from_terms(active, terms);
            }
        }
        // Stable sorting retains component-wise lexical order among peers.
        // Whole path strings differ here: "a__z" sorts after "a0__z".
        scope_order.sort_by_key(|&scope| std::cmp::Reverse(scopes.nodes[scope].depth));
        let mut column_rank = vec![0; columns.len()];
        for (rank, &column) in columns.values().enumerate() {
            column_rank[column] = rank;
        }
        let mut root = Vec::new();
        let reduced = if REDUCE
            && scopes.nodes.len() == 1
            && local
                .values()
                .all(|variants| variants.len() == 1 && variants[0].guard == ONE)
        {
            Self::reduce_fixed_relation(&mut topology, &reference_zx, &columns, &groups[0], limits)?
        } else {
            None
        };
        let mut coordinates = if let Some(reduced) = reduced {
            root = reduced.rows;
            scope_order.clear();
            reduced.coordinates
        } else {
            SurfaceCoordinates::default()
        };
        let width = columns.len().saturating_mul(2);
        let mut aliases = if REDUCE && !scope_order.is_empty() {
            topology.diagram.charge(width)?;
            (0..width).map(Some).collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        for owner in scope_order {
            let rows = std::mem::take(&mut groups[owner]);
            let mut edges = std::mem::take(&mut seams[owner])
                .into_iter()
                .collect::<Vec<_>>();
            // Close lower layers first, as in the ordinary module projector.
            if REDUCE && owner == 0 && !topology.branches.is_empty() && scopes.nodes.len() > 1 {
                // Close within spatial slabs before crossing their cuts.
                // A cut at 2^k joins two already reduced subrelations, so
                // a long shared wire does not repeatedly transport a growing
                // prefix through every instance.
                let long = axes[0];
                let origin = edges
                    .iter()
                    .map(|((a, _), _)| a[long])
                    .min()
                    .unwrap_or_default();
                edges.sort_unstable_by_key(|((a, b), _)| {
                    let level = if a[long] == b[long] {
                        0
                    } else {
                        1 + a[long].max(b[long]).abs_diff(origin).trailing_zeros()
                    };
                    (level, a[2].max(b[2]), *a, *b)
                });
            } else {
                edges.sort_by_key(|((a, b), _)| (a[2].max(b[2]), *a, *b));
            }
            let seams = edges
                .into_iter()
                .map(|((left, right), hadamard)| {
                    let lhs = columns[&SurfaceColumn::Edge(left, right)];
                    let rhs = columns[&SurfaceColumn::Edge(right, left)];
                    (lhs, rhs, hadamard)
                })
                .collect::<Vec<_>>();
            let cache = relations.get(scopes.nodes[owner].path);
            let rows = if REDUCE {
                topology.diagram.charge(seams.len().saturating_mul(8))?;
                let mut equations = crate::summary::relations::seam_equations(&seams);
                for terms in &mut equations {
                    let mut mapped = Vec::with_capacity(terms.len());
                    for &(column, weight) in terms.iter() {
                        if let Some(column) =
                            resolve_alias(&mut aliases, column, &mut topology.diagram)?
                        {
                            mapped.push((column, weight));
                        }
                    }
                    *terms = mapped;
                }
                let reduced = if let Some(cache) = cache {
                    cache.reduce_compact(
                        rows,
                        equations,
                        &column_rank,
                        &mut topology.diagram,
                        limits,
                    )?
                } else {
                    crate::summary::relations::close_relation(
                        rows,
                        &equations,
                        &mut topology.diagram,
                        limits,
                    )?
                };
                topology.diagram.charge(reduced.aliases.len())?;
                // Only completed child relations use these classes; fresh tensors
                // occupy disjoint source-half-edge namespaces.
                for (column, alias) in reduced.aliases {
                    aliases[column] = alias;
                }
                reduced.rows
            } else {
                crate::summary::relations::close_seams(rows, &seams, &mut topology.diagram, limits)?
            };
            if let Some(parent) = scopes.nodes[owner].parent {
                groups[parent].extend(rows);
            } else {
                root = rows;
            }
        }
        if !aliases.is_empty() {
            topology
                .diagram
                .charge(root.iter().map(|row| row.terms().len()).sum())?;
            let live = root
                .iter()
                .flat_map(BooleanRow::terms)
                .map(|&(column, _)| column)
                .collect::<HashSet<_>>();
            for column in 0..width {
                crate::CancellationToken::checkpoint()?;
                let root = resolve_alias(&mut aliases, column, &mut topology.diagram)?;
                aliases[column] = root.filter(|root| live.contains(root));
            }
            topology
                .diagram
                .charge(width.saturating_mul(width.max(1).ilog2() as usize + 1))?;
            coordinates = SurfaceCoordinates::new(aliases);
        }
        Ok(Self {
            topology,
            columns,
            local,
            rows: root,
            coordinates,
            representative_zx: Some((representative, reference_zx)),
            surfaces: Vec::new(),
            limits,
            module_sites,
            next_readout_collection: next_readout_collection(0, limits.max_witness_nodes),
            native_gauges: None,
        })
    }

    fn reduce_fixed_relation(
        topology: &mut GuardedTopology,
        zx: &ZXGraph,
        columns: &BTreeMap<SurfaceColumn, usize>,
        source_rows: &[BooleanRow],
        limits: ModuleCertificationLimits,
    ) -> Result<Option<FixedRelation>, BlockGraphError> {
        // A bounded caller may admit half-edges but not an additional raw table.
        if zx.total_ids() > limits.max_local_columns {
            return Ok(None);
        }
        let Some(reduced) =
            super::reduction::CorrelationReduction::new(zx, &mut topology.diagram, limits)?
        else {
            return Ok(None);
        };
        let width = 2 * columns.len();
        topology
            .diagram
            .charge(width.saturating_mul(width.max(1).ilog2() as usize + 4))?;
        let mut aliases = vec![None; width];
        let mut representatives = vec![usize::MAX; reduced.class_count()];
        let mut surface_columns = vec![usize::MAX; zx.total_ids()];
        for (&column, &index) in columns {
            let (source, _) = column.zx_column(zx).expect("original surface column");
            surface_columns[source] = index;
            for (axis, pauli) in [Pauli::X, Pauli::Z].into_iter().enumerate() {
                if let Some(class) = reduced.native_bit(source, pauli) {
                    let bit = 2 * index + axis;
                    aliases[bit] = Some(class);
                    representatives[class] = representatives[class].min(bit);
                }
            }
        }
        assert!(
            representatives.iter().all(|&bit| bit != usize::MAX),
            "every compact class has an original query"
        );
        let normalized = Self::restore_source_basis(
            zx,
            &surface_columns,
            &aliases,
            source_rows,
            reduced.rows,
            limits.max_matrix_words,
            &mut topology.diagram,
        )?;
        for class in aliases.iter_mut().flatten() {
            *class = representatives[*class];
        }
        let mut rows = Vec::with_capacity(normalized.len());
        for row in normalized {
            topology.diagram.charge(
                row.terms()
                    .len()
                    .saturating_mul(row.terms().len().max(1).ilog2() as usize + 1),
            )?;
            let mut terms = row
                .into_terms()
                .into_iter()
                .map(|(class, value)| (representatives[class], value))
                .collect::<Vec<_>>();
            terms.sort_unstable_by_key(|&(bit, _)| bit);
            rows.push(BooleanRow::from_terms(ONE, terms));
        }
        Ok(Some(FixedRelation {
            coordinates: SurfaceCoordinates::new(aliases),
            rows,
        }))
    }

    fn take_representative_zx(&mut self) -> Result<Arc<ZXGraph>, BlockGraphError> {
        let representative = self.topology.project(ONE)?;
        crate::CancellationToken::checkpoint()?;
        if let Some((projection, zx)) = self.representative_zx.take()
            && Arc::ptr_eq(&projection, &representative)
        {
            return Ok(zx);
        }
        Ok(Arc::new(ZXGraph::from_validated_projection(
            &representative,
        )?))
    }

    fn restore_source_basis(
        zx: &ZXGraph,
        surface_columns: &[usize],
        aliases: &[Option<usize>],
        source_rows: &[BooleanRow],
        rows: Vec<BooleanRow>,
        matrix_limit: usize,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        diagram.charge(source_rows.len().saturating_mul(2))?;
        let mut queries =
            crate::FxHashMap::with_capacity_and_hasher(source_rows.len(), Default::default());
        let mut record = |mut signature: Vec<usize>, query: Vec<usize>| {
            signature.sort_unstable();
            let mut query = query
                .into_iter()
                .filter_map(|bit| aliases[bit])
                .collect::<Vec<_>>();
            super::reduction::cancel_repeated_terms(&mut query);
            queries.insert(
                signature,
                query
                    .into_iter()
                    .map(|class| (class, ONE))
                    .collect::<Vec<_>>(),
            );
        };
        for node in zx.nodes() {
            crate::CancellationToken::checkpoint()?;
            let degree = zx.neighbor_ids(node.id).len();
            diagram.charge(
                degree
                    .saturating_mul(degree.saturating_add(8))
                    .saturating_add(8),
            )?;
            let mut arms = zx
                .neighbor_edges(node.id)
                .map(|(neighbor, edge)| {
                    (zx.nodes()[neighbor].pos.to_array(), surface_columns[edge])
                })
                .collect::<Vec<_>>();
            arms.sort_unstable();
            let arms = arms
                .into_iter()
                .map(|(_, column)| [2 * column, 2 * column + 1])
                .collect::<Vec<_>>();
            match node.kind {
                NodeKind::X | NodeKind::Z => {
                    let cross = usize::from(node.kind == NodeKind::Z);
                    let broadcast = 1 - cross;
                    for (index, pair) in arms.windows(2).enumerate() {
                        record(
                            vec![pair[0][cross], pair[1][cross]],
                            arms[..=index].iter().map(|bits| bits[cross]).collect(),
                        );
                    }
                    let signature = if arms.is_empty() {
                        vec![2 * surface_columns[node.id] + broadcast]
                    } else {
                        arms.iter().map(|bits| bits[broadcast]).collect::<Vec<_>>()
                    };
                    let query = vec![signature[0]];
                    record(signature, query);
                }
                NodeKind::Y => record(arms[0].to_vec(), vec![arms[0][0]]),
                NodeKind::Port | NodeKind::T | NodeKind::Selective(_) => {
                    for bit in arms[0] {
                        record(vec![bit], vec![bit]);
                    }
                }
            }
        }
        diagram.charge(aliases.len())?;
        let width = aliases.iter().flatten().max().map_or(0, |&bit| bit + 1);
        Self::restore_source_basis_packed(rows, source_rows, &queries, width, matrix_limit, diagram)
    }

    fn restore_source_basis_packed(
        rows: Vec<BooleanRow>,
        source_rows: &[BooleanRow],
        queries: &crate::FxHashMap<Vec<usize>, Vec<(usize, DecisionId)>>,
        width: usize,
        matrix_limit: usize,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        crate::CancellationToken::checkpoint()?;
        diagram.charge(rows.len())?;
        let words = width.div_ceil(64);
        let sparse_words = rows
            .iter()
            .fold(0usize, |sum, row| sum.saturating_add(row.terms().len()))
            .saturating_mul(2);
        // Choose storage before allocating; disconnected sparse modes need no dense table.
        if rows
            .len()
            .checked_mul(words)
            .is_none_or(|words| words > matrix_limit || words > sparse_words)
        {
            return Self::restore_source_basis_sparse(rows, source_rows, queries, diagram);
        }
        let mut packed = Vec::with_capacity(rows.len());
        for row in rows {
            crate::CancellationToken::checkpoint()?;
            assert_eq!(row.active, ONE);
            diagram.charge(words.saturating_add(row.terms().len()))?;
            let mut bits = super::CoeffVec::zeros(width);
            for &(column, value) in row.terms() {
                assert_eq!(value, ONE);
                bits.set_bit(column, true);
            }
            packed.push(bits);
        }
        // Full RREF under the original source functionals fixes the same reference section.
        let mut solved = 0;
        let mut seen = rustc_hash::FxHashSet::default();
        let mut signature = Vec::new();
        for source in source_rows.iter().rev() {
            crate::CancellationToken::checkpoint()?;
            if solved == packed.len() {
                break;
            }
            diagram.charge(source.terms().len())?;
            signature.clear();
            signature.extend(source.terms().iter().map(|&(bit, _)| bit));
            let query = &queries[signature.as_slice()];
            diagram.charge(query.len().saturating_mul(2).saturating_add(1))?;
            if query.is_empty() || !seen.insert(query.as_slice()) {
                continue;
            }
            let budget = std::cell::RefCell::new(&mut *diagram);
            solved = super::modular::try_signed_gaussian_elimination_from(
                &mut packed,
                solved,
                [query.as_slice()],
                |row, query| {
                    budget.borrow_mut().charge(query.len().saturating_add(1))?;
                    Ok::<_, BlockGraphError>(
                        query
                            .iter()
                            .fold(false, |value, &(bit, _)| value ^ row.bit(bit)),
                    )
                },
                || {
                    crate::CancellationToken::checkpoint()?;
                    budget.borrow_mut().charge(words.saturating_add(1))?;
                    Ok::<_, BlockGraphError>(())
                },
            )?;
        }
        assert_eq!(
            solved,
            packed.len(),
            "original tensor coefficients span the complete relation"
        );
        packed.reverse();
        let mut rows = Vec::with_capacity(packed.len());
        for row in packed {
            crate::CancellationToken::checkpoint()?;
            diagram.charge(words)?;
            let mut terms = Vec::new();
            for column in row.iter_ones() {
                diagram.charge(2)?;
                terms.push((column, ONE));
            }
            rows.push(BooleanRow::from_terms(ONE, terms));
        }
        Ok(rows)
    }

    fn restore_source_basis_sparse(
        rows: Vec<BooleanRow>,
        source_rows: &[BooleanRow],
        queries: &crate::FxHashMap<Vec<usize>, Vec<(usize, DecisionId)>>,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        let mut signature = Vec::new();
        let mut canonical = BooleanRowSpace::default();
        let mut remaining = BooleanRowSpace::new(rows, diagram)?;
        for source in source_rows.iter().rev() {
            crate::CancellationToken::checkpoint()?;
            if remaining.is_empty() {
                break;
            }
            diagram.charge(source.terms().len())?;
            signature.clear();
            signature.extend(source.terms().iter().map(|&(bit, _)| bit));
            let query = &queries[signature.as_slice()];
            let pivot = remaining.eliminate_linear(query, diagram)?;
            if pivot.active != ZERO {
                canonical.reduce_linear(query, &pivot, diagram)?;
                canonical.push(pivot, diagram)?;
            }
        }
        assert!(
            remaining.is_empty(),
            "original tensor coefficients span the complete relation"
        );
        let mut rows = canonical.into_rows(diagram)?;
        rows.reverse();
        Ok(rows)
    }

    /// Freeze causal named readouts, then derive terminal corrections from that
    /// same source-outcome coordinate system. Earlier corrected parities remain
    /// explicit folds; their physical member rows are never expanded again.
    /// Consumes the working relation before sharing decision ids with physical
    /// lowering. The result retains local incidence instead of full ZX graphs.
    /// Certified fixed native T gadgets use a constant reference relation;
    /// complete witnesses are lifted back before the signed physical queries.
    ///
    /// # Errors
    ///
    /// Returns an error if causal readout planning or resource accounting fails.
    pub fn plan_readouts(mut self) -> Result<GuardedReadoutPlan, BlockGraphError> {
        self.native_gauges = self.certify_native_gauges()?;
        self.plan_causal_readouts::<true, true>()?;
        self.lift_native_surfaces()?;
        self.into_readout_plan()
    }

    fn into_readout_plan(self) -> Result<GuardedReadoutPlan, BlockGraphError> {
        let selectors = self
            .topology
            .resolves
            .iter()
            .copied()
            .collect::<HashMap<_, _>>();
        let local = self
            .local
            .into_iter()
            .map(|(position, variants)| {
                let selector = selectors.get(&IVec3::from_array(position)).copied();
                let variants = variants
                    .into_iter()
                    .map(|variant| {
                        let arms: Box<[LocalArm]> = variant
                            .zx
                            .neighbor_edges(variant.node)
                            .map(|(neighbor, edge_id)| {
                                let target = variant.zx.nodes()[neighbor].pos;
                                LocalArm {
                                    column: self.columns
                                        [&SurfaceColumn::Edge(position, target.to_array())],
                                    target,
                                    reversed: variant.node > neighbor,
                                    hadamard: variant.zx.edge_by_id(edge_id).hadamard,
                                }
                            })
                            .collect();
                        LocalTopology {
                            guard: variant.guard,
                            kind: variant.zx.nodes()[variant.node].kind,
                            center: arms
                                .is_empty()
                                .then(|| self.columns[&SurfaceColumn::Node(position)]),
                            arms,
                            selector,
                        }
                    })
                    .collect();
                (position, variants)
            })
            .collect();
        let mut columns = vec![SurfaceColumn::Node([0; 3]); self.columns.len()];
        for (column, index) in self.columns {
            columns[index] = column;
        }
        let mut plan = GuardedReadoutPlan {
            topology: self.topology,
            surfaces: self.surfaces,
            columns,
            coordinates: self.coordinates,
            local,
            max_witness_nodes: self.limits.max_witness_nodes,
            query_cache: Default::default(),
            case_limit: self.limits.max_guarded_domain_size,
            fragments: Vec::new(),
            fragment_uses: Vec::new(),
        };
        plan.share_module_queries(&self.module_sites)?;
        Ok(plan)
    }

    // The unreclaimed instantiation is used only by the differential test.
    fn plan_causal_readouts<const RECLAIM: bool, const DEFER_WITNESSES: bool>(
        &mut self,
    ) -> Result<(), BlockGraphError> {
        // Bound symbolic history; a full source solve retains the same relation.
        let reclaim_limit = self
            .topology
            .diagram
            .nodes()
            .len()
            .saturating_mul(4)
            .max(READOUT_COLLECTION_TARGET);
        self.plan_causal_readouts_with_fast_path::<RECLAIM, DEFER_WITNESSES, true>(reclaim_limit)
    }

    fn plan_causal_readouts_with_fast_path<
        const RECLAIM: bool,
        const DEFER_WITNESSES: bool,
        const FACTORED: bool,
    >(
        &mut self,
        reclaim_limit: usize,
    ) -> Result<(), BlockGraphError> {
        let actions = self.topology.source.actions();
        let feedback_columns = self.index_feedbacks(&actions)?;
        let zx = self.take_representative_zx()?;
        let mut names = Vec::new();
        let mut crossings = BTreeMap::new();
        let mut basis = std::mem::take(&mut self.rows);
        let physical_columns = self.columns.len() * 2;
        let mut named_coordinates = HashMap::<usize, Vec<(usize, DecisionId)>>::new();
        for action in zx.action_graph().ordered_nodes() {
            self.topology.diagram.charge(1)?;
            let Action::Measure { name, target } = &action.action else {
                continue;
            };
            let axis = match action.measurement {
                // A Y cap's tensor equates its X and Z bits. Selective fills
                // likewise restrict support to I or the selected axis: use a
                // linear coordinate that is one on either permitted axis.
                Some(MeasurementObservable::Concrete(PauliBasis::X | PauliBasis::Y))
                | Some(MeasurementObservable::Selective(crate::SelectiveKind::XY)) => Pauli::X,
                Some(MeasurementObservable::Concrete(PauliBasis::Z))
                | Some(MeasurementObservable::Selective(crate::SelectiveKind::YZ)) => Pauli::Z,
                Some(MeasurementObservable::Selective(crate::SelectiveKind::XZ)) => Pauli::Y,
                None => {
                    return Err(StabilizerError::MeasurementSurfaceUnavailable {
                        mvar: name.clone(),
                    }
                    .into());
                }
            };
            if let MeasureTarget::Node(pos) = target {
                let variants = &self.local[&pos.to_array()];
                self.topology.diagram.charge(variants.len())?;
                if variants.iter().any(|variant| {
                    matches!(
                        variant.zx.nodes()[variant.node].kind,
                        NodeKind::X | NodeKind::Z
                    ) && variant.zx.nodes()[variant.node].kind.cross_pauli() == axis
                }) {
                    crossings.insert(name.clone(), (*pos, axis));
                }
            }
            let (target, axis) = Self::measurement_component(*target, axis, &zx)?;
            let coordinate = physical_columns + names.len();
            for axis in axis.iter_xz() {
                for (column, weight) in self.component_terms(target, axis) {
                    named_coordinates
                        .entry(column)
                        .or_default()
                        .push((coordinate, weight));
                }
            }
            names.push((name.clone(), coordinate));
        }
        for row in &mut basis {
            self.topology.diagram.charge(row.terms().len())?;
            let mut values = BTreeMap::new();
            for &(column, bit) in row.terms() {
                if let Some(coordinates) = named_coordinates.get(&column) {
                    self.topology.diagram.charge(coordinates.len())?;
                    for &(coordinate, weight) in coordinates {
                        let value = values.entry(coordinate).or_insert(ZERO);
                        let bit = self.topology.diagram.apply(BooleanOp::And, bit, weight)?;
                        *value = self.topology.diagram.apply(BooleanOp::Xor, *value, bit)?;
                    }
                }
            }
            for (coordinate, value) in values {
                row.set(coordinate, value);
            }
        }
        if let Some((name, _)) = crossings.first_key_value() {
            basis = self.crossing_readout_coordinates(basis, &zx, &names, name)?;
        }
        let all_resolved = self
            .topology
            .resolves
            .iter()
            .map(|(position, _)| position.to_array())
            .collect();
        // Output exclusion is permanent. Selective fills accumulate as their
        // controls become known; a previously unknown site was required to be
        // identity, which already satisfies either future fill. Keep the source
        // relation separately for terminal and remaining logical readouts.
        let mut causal_basis = if names.is_empty() {
            Vec::new()
        } else {
            self.charge_row_copy(&basis)?;
            let mut rows = basis.clone();
            self.exclude_outputs(&mut rows, &zx)?;
            if RECLAIM {
                // An unresolved site is later restricted to identity, which
                // already satisfies either selector-dependent fill. Apply all
                // fills once; subsequent availability constraints only relax.
                self.fill_selective(&mut rows, &all_resolved)?;
            }
            rows
        };
        self.topology.diagram.charge(self.columns.len())?;
        let mut columns_by_site = HashMap::<[i32; 3], Vec<usize>>::new();
        for (&column, &index) in &self.columns {
            columns_by_site
                .entry(column.source_position())
                .or_default()
                .push(index);
        }
        let names_set = names
            .iter()
            .map(|(name, _)| name.clone())
            .collect::<BTreeSet<_>>();
        let mut known = self
            .topology
            .variables
            .iter()
            .filter_map(|variable| match variable {
                crate::GuardedVariable::Outcome(name) if !names_set.contains(name) => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        // Persistent sparse representatives feed conservative timing before named RREF.
        let column_weights = if RECLAIM && !names.is_empty() {
            self.coordinates
                .support_weights(&mut self.topology.diagram)?
        } else {
            Vec::new()
        };
        let mut availability: Option<GuardedAvailability> = None;
        let mut available_values = None;
        let mut controls = ReadoutControls::default();
        let mut frontier = GuardedPivots::default();
        let mut readout_pivots = GuardedPivots::default();
        let mut equations = Vec::new();
        let mut readout_times = known
            .iter()
            .map(|name| (name.clone(), i64::MIN))
            .collect::<HashMap<_, _>>();
        let mut readout_timing: Option<ReadoutTiming> = None;
        self.topology.diagram.charge(names.len())?;
        let mut unknown = names.iter().collect::<Vec<_>>();
        let mut incremental = RECLAIM;
        let mut reference_basis: Option<ConstantReadoutBasis> = None;
        let use_native = self.native_gauges.is_some();
        let mut unknown_columns = vec![true; names.len()];
        // Any availability subspace of an injective relation is injective.
        // Quotienting by solved unit names preserves this property on the
        // remaining names. Only newly released rows need elimination.
        let certified = RECLAIM
            && FACTORED
            && !use_native
            && !names.is_empty()
            && crossings.is_empty()
            && self.injective_projection(&causal_basis, physical_columns, names.len())?;
        let mut solved_columns = Vec::new();
        while !unknown.is_empty() {
            crate::CancellationToken::checkpoint()?;
            if incremental && !certified && self.topology.diagram.nodes().len() > reclaim_limit {
                // Dead reduction products must not disable incremental solving.
                self.collect_readout_roots(planner_roots(
                    &mut basis,
                    &mut causal_basis,
                    &mut frontier.rows,
                    &mut readout_pivots,
                    &mut availability,
                ))?;
                if self.topology.diagram.nodes().len() > reclaim_limit {
                    self.charge_row_copy(&basis)?;
                    causal_basis = basis.clone();
                    self.exclude_outputs(&mut causal_basis, &zx)?;
                    self.fill_selective(&mut causal_basis, &all_resolved)?;
                    availability = None;
                    frontier = GuardedPivots::default();
                    readout_pivots = GuardedPivots::default();
                    incremental = false;
                    reference_basis = None;
                }
            }
            // Decision-id caches do not own roots across the collection boundary.
            if readout_timing
                .as_ref()
                .is_none_or(|timing| timing.generation != self.topology.diagram.generation())
            {
                readout_timing =
                    Some(self.readout_timing(&names, &readout_times, &actions, certified)?);
            } else {
                readout_timing
                    .as_mut()
                    .expect("timing initialized")
                    .refresh(&mut self.topology.diagram)?;
            }
            let timing = readout_timing.as_mut().expect("timing initialized");
            if available_values.is_none() {
                let mut query = self.topology.availability(&known)?;
                controls = ReadoutControls::new(self, &actions, &mut query)?;
                available_values = Some(query);
            }
            let available_values = available_values.as_mut().expect("availability initialized");
            self.topology
                .refresh_availability(available_values, &known)?;
            if !RECLAIM {
                #[cfg(test)]
                controls.check_frontier(self, &actions, &known);
                self.fill_selective(&mut causal_basis, &controls.resolved)?;
            }
            controls.resolved.clear();
            if !incremental {
                controls.released.clear();
            }
            let mut constraints = Vec::new();
            if !incremental || availability.is_none() {
                let mut blocked_columns = Vec::new();
                for &key in controls.blocked.keys() {
                    let AvailabilityKey::Site(position) = key else {
                        continue;
                    };
                    let columns = &columns_by_site[&position];
                    self.topology.diagram.charge(columns.len())?;
                    blocked_columns.extend(columns.iter().map(|&index| (index, position)));
                }
                blocked_columns.sort_unstable_by_key(|&(index, _)| index);
                for (index, position) in blocked_columns {
                    for axis in 0..2 {
                        // Multiplex permits Z on its live output, but its
                        // physical arms still require known local geometry.
                        if let Some(column) = self.coordinates.bit(2 * index + axis) {
                            constraints
                                .push((AvailabilityKey::Site(position), vec![(column, ONE)]));
                        }
                    }
                }
                for &key in controls.blocked.keys() {
                    let AvailabilityKey::Feedback(ordinal) = key else {
                        continue;
                    };
                    let Action::Feedback { targets, .. } = &actions[ordinal] else {
                        unreachable!("selector columns name selective nodes")
                    };
                    self.topology.diagram.charge(targets.len())?;
                    let mut terms = Vec::new();
                    for target in targets {
                        let variants = &self.local[&self.feedback_anchor(target)];
                        self.topology.diagram.charge(variants.len())?;
                        for variant in variants {
                            for index in self.feedback_support(target, variant)? {
                                terms.push((index, variant.guard));
                            }
                        }
                    }
                    // A source Pauli product can commute through even target
                    // overlaps. Preserve every occurrence in its one linear
                    // functional instead of blocking each component alone.
                    constraints.push((AvailabilityKey::Feedback(ordinal), terms));
                }
            }
            if use_native && incremental {
                debug_assert_eq!(self.topology.domain, ONE);
                if reference_basis.is_none() {
                    reference_basis = Some(ConstantReadoutBasis::new(
                        timing,
                        &names,
                        physical_columns,
                        &mut self.topology.diagram,
                    )?);
                }
                reference_basis
                    .as_mut()
                    .expect("reference basis initialized")
                    .refresh(timing, &mut self.topology.diagram)?;
            }
            if incremental {
                if let Some(availability) = &mut availability {
                    availability.release(
                        std::mem::take(&mut controls.released),
                        &mut self.topology.diagram,
                        |mut row, diagram| {
                            if let Some(basis) = &mut reference_basis {
                                // Accepted equations already remain in this complete RREF.
                                basis.insert(row, diagram)
                            } else {
                                readout_pivots.project(&mut row, diagram)?;
                                if certified {
                                    frontier.insert_named(
                                        row,
                                        physical_columns,
                                        &unknown_columns,
                                        diagram,
                                    )?;
                                } else if !row.terms().is_empty() {
                                    frontier.rows.push(row, diagram)?;
                                }
                                Ok(())
                            }
                        },
                    )?;
                } else {
                    let (state, rows) = GuardedAvailability::new(
                        std::mem::take(&mut causal_basis),
                        &constraints,
                        physical_columns + names.len(),
                        &column_weights,
                        &mut self.topology.diagram,
                    )?;
                    availability = Some(state);
                    if let Some(basis) = &mut reference_basis {
                        for row in rows.into_rows(&mut self.topology.diagram)? {
                            basis.insert(row, &mut self.topology.diagram)?;
                        }
                    } else if certified {
                        for row in rows.into_rows(&mut self.topology.diagram)? {
                            frontier.insert_named(
                                row,
                                physical_columns,
                                &unknown_columns,
                                &mut self.topology.diagram,
                            )?;
                        }
                    } else {
                        frontier.rows = rows;
                    }
                }
            }
            let cached_reference = reference_basis.is_some();
            let available_rows = &frontier.rows;
            // Accepted equations no longer carry unknown names. Borrow their
            // postings as a second, immutable kernel. Only the new equations
            // need a mutable copy for the named pivots.
            let (relevant, accepted) = if !cached_reference && !certified && incremental && FACTORED
            {
                let (rows, accepted) = self.named_component_rows(
                    available_rows,
                    &readout_pivots.rows,
                    &unknown,
                    physical_columns + names.len(),
                )?;
                (Some(rows), accepted)
            } else {
                (None, Vec::new())
            };
            // Restored relations make the named projection non-injective.
            let mut factored =
                if let Some(ids) = relevant.as_ref().filter(|_| readout_pivots.rows.is_empty()) {
                    self.injective_named_candidates(
                        available_rows,
                        ids,
                        &unknown,
                        physical_columns,
                        physical_columns + names.len(),
                    )?
                } else {
                    None
                };
            let reduced = if certified || cached_reference || factored.is_some() {
                BooleanRowSpace::default()
            } else {
                let allowed = if incremental {
                    let rows = if let Some(ids) = &relevant {
                        let mut rows = Vec::with_capacity(ids.len());
                        for &id in ids {
                            let row = available_rows.row(id).expect("selected row exists");
                            self.topology.diagram.charge(row.terms().len() + 1)?;
                            rows.push(row.clone());
                        }
                        rows
                    } else {
                        // Retain the full materialization for differential tests.
                        let rows = available_rows
                            .rows()
                            .chain(readout_pivots.rows.rows())
                            .cloned()
                            .collect::<Vec<_>>();
                        self.charge_row_copy(&rows)?;
                        rows
                    };
                    for row in rows.iter().chain(accepted.iter().copied()) {
                        timing.include(row, &mut self.topology.diagram)?;
                    }
                    BooleanRowSpace::new(rows, &mut self.topology.diagram)?
                } else {
                    self.charge_row_copy(&causal_basis)?;
                    let mut allowed =
                        BooleanRowSpace::new(causal_basis.clone(), &mut self.topology.diagram)?;
                    for (_, terms) in constraints {
                        allowed.eliminate_linear(&terms, &mut self.topology.diagram)?;
                    }
                    for row in allowed.rows() {
                        timing.include(row, &mut self.topology.diagram)?;
                    }
                    allowed
                };
                // Keep only named pivots. Physical kernel pivots normalize
                // those rows, but their own forms are never used here.
                self.reduce_named_rows(
                    allowed,
                    unknown.iter().map(|(_, column)| *column),
                    &timing.columns,
                    incremental,
                    &accepted,
                    &mut equations,
                )?
            };
            let mut candidates = Vec::new();
            for (index, (name, wanted)) in unknown.iter().enumerate() {
                self.topology.diagram.charge(1)?;
                if let Some(basis) = &reference_basis {
                    let Some((row, time)) = basis.ready_candidate(
                        *wanted,
                        &unknown_columns,
                        &timing.columns,
                        &mut self.topology.diagram,
                    )?
                    else {
                        continue;
                    };
                    candidates.push((name.clone(), *wanted, Cow::Borrowed(row), None, time));
                    continue;
                }
                let row = if certified {
                    let Some(&owner) = frontier.owners.get(wanted) else {
                        continue;
                    };
                    Cow::Borrowed(frontier.rows.row(owner).expect("live named pivot"))
                } else if let Some(factored) = &mut factored {
                    let Some(row) = factored[index].take() else {
                        continue;
                    };
                    Cow::Owned(row)
                } else {
                    Cow::Owned(self.named_row(&reduced, *wanted)?)
                };
                let named =
                    Self::named_terms(&row, physical_columns, physical_columns + names.len());
                if row.active != ONE
                    || named.iter().any(|&(column, _)| {
                        column != *wanted && unknown_columns[column - physical_columns]
                    })
                {
                    continue;
                }
                let mut ready = true;
                for &(_, bit) in row.terms() {
                    if !available_values.available(bit, &mut self.topology.diagram)? {
                        ready = false;
                        break;
                    }
                }
                if !ready {
                    continue;
                }
                let feedbacks = self.feedbacks::<RECLAIM>(&row, &actions, &feedback_columns)?;
                let mut time = timing.row(&row, *wanted, &mut self.topology.diagram)?;
                for &(_, guard) in &feedbacks {
                    time = time.max(timing.decision(guard, &mut self.topology.diagram)?);
                }
                candidates.push((name.clone(), *wanted, row, Some(feedbacks), time));
            }
            // A newly known outcome can unlock a shorter witness through a
            // pending control, a symbolic kernel or a previously unavailable
            // named row. Rows outside the unknown names' components cannot
            // join their witnesses, so only component coefficients can block.
            let mut blocking = Vec::new();
            if !controls.blocked.is_empty() && candidates.len() > 1 {
                let mut block = |row: &BooleanRow| -> Result<(), BooleanResourceError> {
                    for root in
                        std::iter::once(row.active).chain(row.terms().iter().map(|&(_, bit)| bit))
                    {
                        self.topology.diagram.charge(1)?;
                        if !available_values.available(root, &mut self.topology.diagram)? {
                            blocking.push(root);
                        }
                    }
                    Ok(())
                };
                if let Some(ids) = &relevant {
                    for &id in ids {
                        block(available_rows.row(id).expect("selected row exists"))?;
                    }
                    for &row in &accepted {
                        block(row)?;
                    }
                } else {
                    for row in available_rows.rows() {
                        block(row)?;
                    }
                }
                for row in &causal_basis {
                    block(row)?;
                }
            }
            // The final budget check may remap the diagram. Query images and
            // unselected local candidate rows cannot retain unlisted roots.
            drop((factored, reduced, accepted));
            if candidates.is_empty() {
                if unknown.len() > 1 && crossings.is_empty() {
                    self.diagnose_linear_crossings(&zx, &basis, &names)?;
                }
                return Err(StabilizerError::UnavailableControlParity {
                    mvar: unknown[0].0.clone(),
                    deadline: i64::MAX,
                }
                .into());
            }
            // Recompute after the first tier that unblocks a root. Unrelated
            // tiers need no separate matrix solve.
            if controls.blocked.is_empty() || candidates.len() == 1 {
                let learned = available_values.learn(
                    candidates.iter().map(|(name, _, _, _, _)| name.as_str()),
                    &mut self.topology.diagram,
                )?;
                controls.learn(self, &actions, available_values, learned)?;
            } else {
                let count = candidates.len();
                self.topology
                    .diagram
                    .charge(count.saturating_mul(count.ilog2() as usize + 1))?;
                let mut tiers = candidates
                    .iter()
                    .map(|(name, _, _, _, time)| (*time, name.as_str()))
                    .collect::<Vec<_>>();
                tiers.sort_unstable_by_key(|&(time, _)| time);
                let mut cutoff = i64::MAX;
                for tier in tiers.chunk_by(|left, right| left.0 == right.0) {
                    let learned = available_values.learn(
                        tier.iter().map(|&(_, name)| name),
                        &mut self.topology.diagram,
                    )?;
                    let mut unlocked = controls.learn(self, &actions, available_values, learned)?;
                    for &root in &blocking {
                        self.topology.diagram.charge(1)?;
                        if available_values.available(root, &mut self.topology.diagram)? {
                            unlocked = true;
                            break;
                        }
                    }
                    if unlocked {
                        cutoff = tier[0].0;
                        break;
                    }
                }
                candidates.retain(|(_, _, _, _, time)| *time <= cutoff);
            }
            // Freeze the complete frontier before changing any pivot priorities.
            let mut selected = Vec::with_capacity(candidates.len());
            for (name, column, row, feedbacks, time) in candidates {
                if let Some(&(position, axis)) = crossings.get(&name) {
                    self.check_crossing_readout(&zx, &row, &name, position, axis)?;
                }
                let feedbacks = match feedbacks {
                    Some(feedbacks) => feedbacks,
                    None => self.feedbacks::<RECLAIM>(&row, &actions, &feedback_columns)?,
                };
                let folds =
                    Self::named_terms(&row, physical_columns, physical_columns + names.len())
                        .iter()
                        .filter(|&&(column, _)| !unknown_columns[column - physical_columns])
                        .map(|&(column, bit)| (names[column - physical_columns].0.clone(), bit))
                        .collect();
                if let Cow::Borrowed(row) = &row {
                    self.topology.diagram.charge(row.terms().len())?;
                }
                let row = row.into_owned();
                let surface = GuardedSurface {
                    kind: GuardedSurfaceKind::Readout {
                        name: name.clone(),
                        folds,
                    },
                    feedbacks,
                    row,
                };
                selected.push((name, column, surface, time));
            }
            let candidates = selected;
            let reclaim = incremental && candidates.len() < unknown.len();
            let reclaim_quotient = reclaim && reference_basis.is_none();
            if reclaim && let Some(basis) = &mut reference_basis {
                for &(_, column, _, time) in &candidates {
                    basis.make_known(
                        column,
                        (time, std::cmp::Reverse(column)),
                        &mut self.topology.diagram,
                    )?;
                }
            }
            timing.learn(
                candidates
                    .iter()
                    .map(|(name, _, _, time)| (name.as_str(), *time)),
                &mut self.topology.diagram,
            )?;
            let mut reclaimed = Vec::new();
            self.topology.diagram.charge(candidates.len())?;
            for (name, column, surface, time) in candidates {
                unknown_columns[column - physical_columns] = false;
                readout_times.insert(name.clone(), time);
                known.insert(name);
                if reclaim_quotient {
                    if certified {
                        // No other live row contains this full pivot. Removing
                        // its owner leaves RREF on exactly the unsolved names.
                        let owner = frontier
                            .owners
                            .remove(&column)
                            .expect("accepted named pivot");
                        frontier.rows.take(owner, &mut self.topology.diagram)?;
                    }
                    self.topology.diagram.charge(surface.row.terms().len())?;
                    let mut row = surface.row.clone();
                    // Candidate coefficients were simplified on the source
                    // domain. They represent a source relation only there.
                    row.active = self.topology.domain;
                    reclaimed.push(row);
                }
                if certified {
                    solved_columns.push(column);
                }
                self.surfaces.push(surface);
            }
            self.topology.diagram.charge(unknown.len())?;
            unknown.retain(|(_, column)| unknown_columns[*column - physical_columns]);
            if reclaim_quotient {
                self.reclaim_readouts(
                    &mut frontier.rows,
                    &mut readout_pivots,
                    reclaimed,
                    (!certified).then_some(column_weights.as_slice()),
                )?;
            }
            self.check_readout_roots(planner_roots(
                &mut basis,
                &mut causal_basis,
                &mut frontier.rows,
                &mut readout_pivots,
                &mut availability,
            ))?;
        }
        drop(reference_basis);
        drop((
            causal_basis,
            availability,
            frontier,
            readout_pivots,
            available_values,
            readout_timing,
            column_weights,
        ));
        let lifted = if certified {
            self.lift_output_frames(&zx, &mut basis, &solved_columns)?
        } else {
            None
        };
        let TerminalReadouts {
            output_axes,
            output_rows,
            remaining,
        } = match lifted {
            Some(frames) => frames,
            None => self.terminal_readouts::<RECLAIM, DEFER_WITNESSES>(&zx, basis, &names)?,
        };
        let output_columns = if RECLAIM {
            self.index_output_axes(&output_axes)?
        } else {
            BTreeMap::new()
        };
        let mut output_rows = output_rows.into_iter();
        for (index, &(port, axis, active)) in output_axes.iter().enumerate() {
            let row = if active {
                output_rows
                    .next()
                    .expect("each active output retains its row")
            } else {
                BooleanRow::new(ZERO)
            };
            let folds = if RECLAIM && active {
                self.output_folds(&row, index, &output_axes, &output_columns)?
            } else {
                Vec::new()
            };
            let feedbacks = self.feedbacks::<RECLAIM>(&row, &actions, &feedback_columns)?;
            self.surfaces.push(GuardedSurface {
                kind: GuardedSurfaceKind::OutputFrame {
                    port,
                    basis: if axis == 0 {
                        PauliBasis::Z
                    } else {
                        PauliBasis::X
                    },
                    folds,
                },
                feedbacks,
                row,
            });
        }
        drop(output_columns);
        // The kernel also contains closed logical surfaces: memory and
        // stability readouts have no input or output Port support.
        for row in remaining {
            let feedbacks = self.feedbacks::<RECLAIM>(&row, &actions, &feedback_columns)?;
            self.surfaces.push(GuardedSurface {
                kind: GuardedSurfaceKind::LogicalReadout,
                feedbacks,
                row,
            });
        }
        // Physical lowering retains decision ids in its own caches. Finish the
        // planning stage with only live functions before those ids escape.
        self.collect_readout_roots(std::iter::empty())?;
        self.check_budget()
    }

    /// General terminal kernel, including conditional ranks, unused input
    /// directions, protected resources and closed logical surfaces.
    fn terminal_readouts<const RECLAIM: bool, const DEFER_WITNESSES: bool>(
        &mut self,
        zx: &ZXGraph,
        mut basis: Vec<BooleanRow>,
        names: &[(String, usize)],
    ) -> Result<TerminalReadouts, BlockGraphError> {
        let physical_columns = 2 * self.columns.len();
        let (input_nodes, resource_nodes) = authored_boundary_columns(zx);
        let mut output_ports = zx.output_ports();
        if DEFER_WITNESSES {
            // Stable terminal choices inspect only these explicit constraints.
            // Reconstruct raw physical support before feedback and final kernel
            // reduction; a zero-core private row must remain live until then.
            self.topology.diagram.charge(
                zx.nodes()
                    .len()
                    .saturating_add(self.topology.resolves.len()),
            )?;
            // Output pivots and selective fills never query input or protected
            // resource columns. Keep their exact payload on the witness tape
            // until input normalization actually needs it.
            let positions = output_ports
                .iter()
                .copied()
                .chain(
                    zx.nodes()
                        .iter()
                        .filter(|node| node.role == crate::PortRole::Multiplex)
                        .map(|node| node.pos),
                )
                .chain(self.topology.resolves.iter().map(|&(position, _)| position));
            let core = positions
                .flat_map(|position| {
                    self.node_components(position.to_array())
                        .into_iter()
                        .flatten()
                        .map(|(column, _)| column)
                })
                .chain(names.iter().map(|(_, column)| *column))
                .collect::<Vec<_>>();
            self.topology
                .diagram
                .start_witness_tape(core, self.limits.max_witness_nodes)?;
            for row in &mut basis {
                row.defer_coefficients(&mut self.topology.diagram)?;
            }
        }
        // Remove the named coordinates before resolving terminal measurements.
        // This is the kernel used by RuntimeStabilizerBasis::for_output_frames.
        let mut basis = BooleanRowSpace::new(basis, &mut self.topology.diagram)?;
        for (_, coordinate) in names {
            basis.eliminate_column(*coordinate, &mut self.topology.diagram)?;
        }
        self.check_terminal_roots([&mut basis], [], std::iter::empty())?;
        self.topology.diagram.charge(self.topology.resolves.len())?;
        for index in 0..self.topology.resolves.len() {
            self.fill_selective_site(&mut basis, index)?;
            // Terminal planning owns every live row here. Reclaim temporary
            // fill products before the next site can exhaust the arena.
            self.check_terminal_roots([&mut basis], [], std::iter::empty())?;
        }
        self.check_terminal_roots([&mut basis], [], std::iter::empty())?;
        let mut output_rows = BooleanRowSpace::default();
        let mut output_axes = Vec::new();
        let mut output_gates = HashMap::new();
        if RECLAIM {
            // Output order may change the chosen free axes under conditional
            // rank. Preserve the authored pivot activations using only the
            // small output projection, then reorder the physical witnesses.
            let mut projections = Vec::new();
            for &port in &output_ports {
                let axes = if zx
                    .node_at(port)
                    .expect("output ports come from this ZX graph")
                    .role
                    == crate::PortRole::Multiplex
                {
                    1
                } else {
                    2
                };
                projections.extend(
                    [Pauli::X, Pauli::Z]
                        .into_iter()
                        .take(axes)
                        .map(|axis| (port, axis)),
                );
            }
            let output_columns = projections
                .iter()
                .flat_map(|&(port, axis)| {
                    self.component_terms(SurfaceColumn::Node(port.to_array()), axis)
                        .into_iter()
                        .map(|(column, _)| column)
                })
                .collect::<BTreeSet<_>>();
            let mut projected = BooleanRowSpace::default();
            for row in basis.rows() {
                self.topology.diagram.charge(row.terms().len())?;
                projected.push(
                    BooleanRow::from_terms(
                        row.active,
                        row.terms()
                            .iter()
                            .copied()
                            .filter(|(column, _)| output_columns.contains(column)),
                    ),
                    &mut self.topology.diagram,
                )?;
            }
            for (port, axis) in projections {
                let terms = self.component_terms(SurfaceColumn::Node(port.to_array()), axis);
                // Only the activation escapes this projection. Use the
                // shortest witness for a single coordinate to keep fill
                // sparse without changing the physical pivot order below.
                let pivot = match terms.as_slice() {
                    &[(column, weight)] => projected.eliminate_column_when_sparse(
                        column,
                        weight,
                        &mut self.topology.diagram,
                    )?,
                    _ => projected.eliminate_linear(&terms, &mut self.topology.diagram)?,
                };
                output_gates.insert((port, axis), pivot.active);
                self.check_terminal_roots(
                    [&mut basis, &mut projected],
                    [],
                    output_gates.values_mut(),
                )?;
            }
            self.topology.diagram.charge(
                output_ports
                    .len()
                    .saturating_mul(output_ports.len().max(1).ilog2() as usize + 1),
            )?;
            output_ports.sort_unstable_by_key(|port| {
                std::cmp::Reverse(
                    [Pauli::X, Pauli::Z]
                        .into_iter()
                        .flat_map(|axis| {
                            self.original_component_terms(
                                SurfaceColumn::Node(port.to_array()),
                                axis,
                            )
                        })
                        .map(|(column, _)| column)
                        .min(),
                )
            });
        }
        for port in output_ports {
            for (axis, component) in [Pauli::X, Pauli::Z].into_iter().enumerate() {
                if axis == 1
                    && zx
                        .node_at(port)
                        .expect("output ports come from this ZX graph")
                        .role
                        == crate::PortRole::Multiplex
                {
                    output_axes.push((port, axis, false));
                    continue;
                }
                let gate = output_gates.get(&(port, component)).copied().unwrap_or(ONE);
                let terms = self.component_terms(SurfaceColumn::Node(port.to_array()), component);
                let gated = terms
                    .iter()
                    .map(|&(column, weight)| {
                        Ok((
                            column,
                            self.topology.diagram.apply(BooleanOp::And, weight, gate)?,
                        ))
                    })
                    .collect::<Result<Vec<_>, BooleanResourceError>>()?;
                let pivot = basis.eliminate_linear(&gated, &mut self.topology.diagram)?;
                // Keep the physical witnesses triangular. Expanding each
                // earlier row through every later pivot can make its Boolean
                // transport coefficients exponential. The emitted frame DAG
                // performs this same back-substitution on decoded residuals.
                if !RECLAIM {
                    output_rows.reduce_linear(&terms, &pivot, &mut self.topology.diagram)?;
                }
                output_axes.push((port, axis, pivot.active != ZERO));
                output_rows.push(pivot, &mut self.topology.diagram)?;
                drop((terms, gated));
                self.check_terminal_roots(
                    [&mut basis, &mut output_rows],
                    [],
                    output_gates.values_mut(),
                )?;
            }
        }
        drop(output_gates);
        let (inputs, resources) = (input_nodes, resource_nodes);
        let components = |node: usize| {
            [Pauli::X, Pauli::Z]
                .map(|axis| (SurfaceColumn::Node(zx.nodes()[node].pos.to_array()), axis))
        };
        let inputs = inputs.into_iter().flat_map(components).collect::<Vec<_>>();
        // Source T resources and public Ports cannot belong to optional arms.
        // Multiplex Z was deliberately not pivoted as an output above.
        let protected = resources
            .into_iter()
            .flat_map(components)
            .chain(
                zx.nodes()
                    .iter()
                    .filter(|node| node.role == crate::PortRole::Multiplex)
                    .map(|node| components(node.id)[1]),
            )
            .collect::<Vec<_>>();
        let mut basis = basis.into_rows(&mut self.topology.diagram)?;
        if DEFER_WITNESSES && !basis.is_empty() {
            // The global kernel needs input and protected-resource projections,
            // not every physical coefficient. Keep the same source-ordered solve
            // while its row operations compose the remaining passive transfers.
            self.topology
                .diagram
                .charge(inputs.len().saturating_add(protected.len()))?;
            let mut front = Vec::new();
            for &(column, axis) in inputs.iter().chain(&protected) {
                let terms = self.component_terms(column, axis);
                self.topology.diagram.charge(terms.len())?;
                front.extend(terms.into_iter().map(|(column, _)| column));
            }
            let mut outputs = output_rows.into_rows(&mut self.topology.diagram)?;
            self.topology
                .diagram
                .charge(basis.len().saturating_add(outputs.len()).saturating_mul(2))?;
            let remaining = basis.len();
            basis.append(&mut outputs);
            self.topology
                .diagram
                .extend_witness_front(&front, &mut basis)?;
            outputs = basis.split_off(remaining);
            output_rows = BooleanRowSpace::new(outputs, &mut self.topology.diagram)?;
            self.check_terminal_roots([&mut output_rows], [&mut basis], std::iter::empty())?;
        }
        self.normalize_output_inputs(&mut basis, &mut output_rows, &inputs, &protected)?;
        let mut output_rows = output_rows.into_rows(&mut self.topology.diagram)?;
        if DEFER_WITNESSES {
            for index in 0..basis.len() {
                basis[index].expand_coefficients(&mut self.topology.diagram)?;
                self.check_terminal_roots([], [&mut basis, &mut output_rows], std::iter::empty())?;
            }
            for index in 0..output_rows.len() {
                output_rows[index].expand_coefficients(&mut self.topology.diagram)?;
                self.check_terminal_roots([], [&mut basis, &mut output_rows], std::iter::empty())?;
            }
            self.topology.diagram.finish_witness_tape();
            self.check_readout_roots(
                basis
                    .iter_mut()
                    .chain(output_rows.iter_mut())
                    .flat_map(BooleanRow::decisions_mut),
            )?;
        }
        if RECLAIM && !self.topology.variables.is_empty() {
            self.shorten_output_rows(&mut output_rows, &output_axes, &mut basis)?;
        }
        let input_columns = inputs
            .iter()
            .flat_map(|&(column, axis)| {
                self.component_terms(column, axis)
                    .into_iter()
                    .map(|(column, _)| column)
            })
            .collect::<Vec<_>>();
        let remaining = reduce_boolean_rows(
            basis,
            input_columns.into_iter().chain(0..physical_columns),
            &mut self.topology.diagram,
        )?;
        Ok(TerminalReadouts {
            output_axes,
            output_rows,
            remaining,
        })
    }

    /// Normalize erased input operators within the selected resource class.
    /// Only zero-output relations that preserve prepared T resources and the
    /// unpivoted Multiplex Z direction can change the input representative.
    /// The scalar planner uses this same restricted input normalization.
    fn normalize_output_inputs(
        &mut self,
        remaining: &mut [BooleanRow],
        outputs: &mut BooleanRowSpace,
        inputs: &[(SurfaceColumn, Pauli)],
        protected: &[(SurfaceColumn, Pauli)],
    ) -> Result<(), BlockGraphError> {
        if outputs.is_empty() || inputs.is_empty() {
            return Ok(());
        }
        self.topology.diagram.charge(inputs.len())?;
        let input_columns = inputs
            .iter()
            .flat_map(|&(column, axis)| {
                self.component_terms(column, axis)
                    .into_iter()
                    .map(|(column, _)| column)
            })
            .collect::<BTreeSet<_>>();
        let mut input_support = false;
        for row in remaining.iter() {
            self.topology.diagram.charge(row.terms().len())?;
            if row
                .terms()
                .iter()
                .any(|&(column, _)| input_columns.contains(&column))
            {
                input_support = true;
                break;
            }
        }
        if !input_support {
            return Ok(());
        }
        self.charge_row_copy(remaining)?;
        let mut kernel = BooleanRowSpace::new(remaining.to_vec(), &mut self.topology.diagram)?;
        for &(column, axis) in protected {
            let terms = self.component_terms(column, axis);
            kernel.eliminate_linear(&terms, &mut self.topology.diagram)?;
            self.check_terminal_roots([outputs, &mut kernel], [remaining], std::iter::empty())?;
        }
        for &(column, axis) in inputs {
            let terms = self.component_terms(column, axis);
            let pivot = kernel.eliminate_linear(&terms, &mut self.topology.diagram)?;
            outputs.reduce_linear(&terms, &pivot, &mut self.topology.diagram)?;
            self.check_terminal_roots([outputs, &mut kernel], [remaining], std::iter::empty())?;
        }
        Ok(())
    }

    fn charge_row_copy(&mut self, rows: &[BooleanRow]) -> Result<(), BooleanResourceError> {
        self.topology.diagram.charge(rows.len())?;
        for row in rows {
            self.topology.diagram.charge(row.terms().len())?;
        }
        Ok(())
    }

    fn exclude_outputs(
        &mut self,
        rows: &mut Vec<BooleanRow>,
        zx: &ZXGraph,
    ) -> Result<(), BooleanResourceError> {
        let mut remaining = BooleanRowSpace::new(std::mem::take(rows), &mut self.topology.diagram)?;
        for port in zx.output_ports() {
            let axes = if zx
                .node_at(port)
                .expect("output ports come from this ZX graph")
                .role
                == crate::PortRole::Multiplex
            {
                1
            } else {
                2
            };
            for terms in self.node_components(port.to_array()).iter().take(axes) {
                remaining.eliminate_linear(terms, &mut self.topology.diagram)?;
            }
        }
        *rows = remaining.into_rows(&mut self.topology.diagram)?;
        Ok(())
    }

    fn readout_timing(
        &mut self,
        names: &[(String, usize)],
        known: &HashMap<String, i64>,
        actions: &[Action],
        defer_columns: bool,
    ) -> Result<ReadoutTiming, BlockGraphError> {
        self.topology.diagram.charge(
            self.topology
                .variables
                .len()
                .saturating_mul(3)
                .saturating_add(names.len().saturating_mul(4))
                .saturating_add(self.columns.len().saturating_mul(9)),
        )?;
        let outcome_time = |name: &str| known.get(name).copied().unwrap_or(i64::MAX);
        let variables = self
            .topology
            .variables
            .iter()
            .map(|variable| match variable {
                crate::GuardedVariable::Outcome(name) => outcome_time(name),
                crate::GuardedVariable::Branch { .. } => i64::MAX,
            })
            .collect();
        let mut timing = ReadoutTiming::new(
            vec![i64::MIN; 2 * self.columns.len() + names.len()],
            variables,
            self.topology.domain,
            self.topology.diagram.generation(),
        );
        let outcomes = self
            .topology
            .variables
            .iter()
            .enumerate()
            .filter_map(|(index, variable)| match variable {
                crate::GuardedVariable::Outcome(name) => Some((name, index)),
                crate::GuardedVariable::Branch { .. } => None,
            })
            .collect::<HashMap<_, _>>();
        timing.outcomes = names
            .iter()
            .map(|(name, column)| (name.clone(), (outcomes.get(name).copied(), *column)))
            .collect();
        // Structural choices require their source conditions, not a clock
        // inferred from the branch variable's numeric index.
        for (index, variable) in self.topology.variables.iter().enumerate() {
            if let crate::GuardedVariable::Branch { condition, .. } = variable {
                timing.branches.push((index, *condition));
            }
        }
        // Static layer bounds need no profile or per-wave work. Record
        // only nonconstant guards, in original (pre-alias) coordinates.
        let mut guards = crate::FxHashMap::<usize, Vec<DecisionId>>::default();
        for (&column, &index) in &self.columns {
            let (left, right) = match column {
                SurfaceColumn::Node(position) => (position, position),
                SurfaceColumn::Edge(left, right) => (left, right),
            };
            let time = i64::from(left[2].max(right[2]));
            for original in [2 * index, 2 * index + 1] {
                if let Some(column) = self.coordinates.bit(original) {
                    let priority = (time, std::cmp::Reverse(original));
                    timing.fixed_columns[column] = timing.fixed_columns[column].max(priority);
                }
            }
            for position in [left, right] {
                let variants = &self.local[&position];
                self.topology
                    .diagram
                    .charge(variants.len().saturating_mul(2))?;
                for variant in variants {
                    if !matches!(variant.guard, ZERO | ONE) {
                        guards.entry(2 * index).or_default().push(variant.guard);
                        guards.entry(2 * index + 1).or_default().push(variant.guard);
                    }
                }
            }
        }
        timing.base_columns.copy_from_slice(&timing.fixed_columns);
        timing.columns.copy_from_slice(&timing.fixed_columns);
        for (name, column) in names {
            let priority = (outcome_time(name), std::cmp::Reverse(*column));
            timing.columns[*column] = priority;
            timing.base_columns[*column] = priority;
            timing.fixed_columns[*column] = priority;
        }
        self.topology.diagram.charge(actions.len())?;
        for action in actions {
            let Action::Feedback { targets, condition } = action else {
                continue;
            };
            let condition = condition
                .as_ref()
                .map_or(ONE, |expr| self.topology.condition(expr));
            let mut columns = HashMap::<usize, DecisionId>::new();
            self.topology.diagram.charge(targets.len())?;
            for target in targets {
                let mut target_columns = HashMap::<usize, DecisionId>::new();
                let variants = &self.local[&self.feedback_anchor(target)];
                self.topology.diagram.charge(variants.len())?;
                for variant in variants {
                    let support = self.original_feedback_support(target, variant)?;
                    self.topology.diagram.charge(support.len())?;
                    for column in support {
                        let guard = target_columns.entry(column).or_insert(ZERO);
                        *guard =
                            self.topology
                                .diagram
                                .apply(BooleanOp::Or, *guard, variant.guard)?;
                    }
                }
                self.topology.diagram.charge(target_columns.len())?;
                for (column, guard) in target_columns {
                    let coefficient = columns.entry(column).or_insert(ZERO);
                    *coefficient =
                        self.topology
                            .diagram
                            .apply(BooleanOp::Xor, *coefficient, guard)?;
                }
            }
            self.topology.diagram.charge(columns.len())?;
            for (column, coefficient) in columns {
                let guard = self
                    .topology
                    .diagram
                    .apply(BooleanOp::And, coefficient, condition)?;
                if !matches!(guard, ZERO | ONE) {
                    guards.entry(column).or_default().push(guard);
                }
            }
        }
        if let Some(gauges) = &self.native_gauges {
            for (gauge, &(_, selector)) in gauges.iter().zip(&self.topology.resolves) {
                guards
                    .entry(gauge.generator[0] ^ 1)
                    .or_default()
                    .push(selector);
            }
        }
        self.topology.diagram.charge(
            guards
                .len()
                .saturating_mul(guards.len().max(1).ilog2() as usize + 2),
        )?;
        for (original, guards) in guards {
            let Some(column) = self.coordinates.bit(original) else {
                continue;
            };
            if defer_columns {
                timing.deferred.entry(column).or_default().extend(guards);
            } else {
                timing.pending.push(ColumnTiming {
                    column,
                    original,
                    guards,
                });
            }
        }
        timing
            .pending
            .sort_unstable_by_key(|profile| (profile.column, profile.original));
        timing.refresh(&mut self.topology.diagram)?;
        Ok(timing)
    }

    fn reduce_named_rows(
        &mut self,
        mut remaining: BooleanRowSpace,
        names: impl Iterator<Item = usize>,
        timing: &[ColumnTime],
        sparse: bool,
        accepted: &[&BooleanRow],
        equations: &mut Vec<BooleanRow>,
    ) -> Result<BooleanRowSpace, BooleanResourceError> {
        let eliminate = |remaining: &mut BooleanRowSpace, column, diagram: &mut _| {
            if sparse {
                remaining.eliminate_column_sparse(column, diagram)
            } else {
                remaining.eliminate_column(column, diagram)
            }
        };
        let mut named = BooleanRowSpace::default();
        for column in names {
            let pivot = eliminate(&mut remaining, column, &mut self.topology.diagram)?;
            if pivot.active != ZERO {
                named.reduce_column(column, &pivot, &mut self.topology.diagram)?;
                named.push(pivot, &mut self.topology.diagram)?;
            }
        }
        if !accepted.is_empty() {
            return self.reduce_transposed(
                remaining.rows().chain(accepted.iter().copied()),
                named,
                timing,
                equations,
            );
        }
        // For these conservative column weights, eliminating late support
        // first favors an earlier witness, including the cost of known folds.
        // This does not optimize latency independently in each Boolean branch.
        let columns = remaining.columns().len();
        self.topology
            .diagram
            .charge(columns.saturating_mul(columns.max(1).ilog2() as usize + 2))?;
        let mut physical_and_known = remaining.columns().collect::<Vec<_>>();
        physical_and_known.sort_unstable_by_key(|&column| {
            std::cmp::Reverse(
                timing
                    .get(column)
                    .copied()
                    .unwrap_or((i64::MIN, std::cmp::Reverse(column))),
            )
        });
        for column in physical_and_known {
            if remaining.is_empty() {
                break;
            }
            let pivot = eliminate(&mut remaining, column, &mut self.topology.diagram)?;
            named.reduce_column(column, &pivot, &mut self.topology.diagram)?;
        }
        Ok(named)
    }

    /// Normalize only the queried rows, in the dual system. Each remaining
    /// kernel row is a free multiplier. Visit physical coordinates in the same
    /// priority order as primal elimination, picking a new multiplier whenever
    /// the coordinate can be zeroed. A dependent equation leaves the unique
    /// residual on that coordinate. The other right-hand sides are the named
    /// rows, reduced simultaneously without expanding the kernel witnesses.
    fn reduce_transposed<'a>(
        &mut self,
        kernel: impl Iterator<Item = &'a BooleanRow>,
        named: BooleanRowSpace,
        timing: &[ColumnTime],
        equations: &mut Vec<BooleanRow>,
    ) -> Result<BooleanRowSpace, BooleanResourceError> {
        let diagram = &mut self.topology.diagram;
        // Reuse per-coordinate row buffers across causal waves. Only touched
        // coordinates are sorted and cleared. No decision survives collection
        // through this scratch storage.
        if equations.is_empty() {
            diagram.charge(timing.len())?;
            equations.resize_with(timing.len(), BooleanRow::default);
        }
        let mut columns = Vec::new();
        let mut ordered = Vec::new();
        for row in kernel {
            // The cached sort key scans the complete support once per row.
            diagram.charge(row.terms().len().saturating_add(1))?;
            ordered.push(row);
        }
        let mut kernel = ordered;
        diagram.charge(
            kernel
                .len()
                .saturating_mul(kernel.len().max(1).ilog2() as usize + 2),
        )?;
        // Start with multipliers covering the earliest elimination priorities.
        // For ties prefer the most recently accepted rows to keep fill sparse.
        kernel.reverse();
        kernel.sort_by_cached_key(|r| {
            std::cmp::Reverse(r.terms().iter().map(|&(c, _)| timing[c]).max())
        });
        let width = kernel.len();
        let mut pivots = vec![BooleanRow::new(ZERO); width];
        for (id, row) in kernel.into_iter().enumerate() {
            diagram.charge(row.terms().len().saturating_mul(2))?;
            for &(column, bit) in row.terms() {
                let bit = diagram.apply(BooleanOp::And, row.active, bit)?;
                if bit != ZERO {
                    let equation = &mut equations[column];
                    if equation.terms().is_empty() {
                        columns.push(column);
                    }
                    equation.set(id, bit);
                }
            }
        }
        let mut result = named.into_rows(diagram)?;
        for (id, row) in result.iter_mut().enumerate() {
            diagram.charge(row.terms().len())?;
            let mut unchanged = BooleanRow::new(row.active);
            for &(c, bit) in row.terms() {
                let equation = &mut equations[c];
                if equation.terms().is_empty() {
                    unchanged.set(c, bit);
                } else {
                    equation.set(id + width, bit);
                }
            }
            *row = unchanged;
        }
        diagram.charge(
            columns
                .len()
                .saturating_mul(columns.len().max(1).ilog2() as usize + 2),
        )?;
        columns.sort_unstable_by_key(|&c| std::cmp::Reverse(timing[c]));
        diagram.charge(columns.len())?;
        for c in columns {
            let equation = &mut equations[c];
            // The diagonal of each pivot is implicit. Eliminating a
            // multiplier only changes higher columns, so stale entries in
            // the consumed prefix never need removing or copying.
            let mut cursor = 0;
            let mut free = ONE;
            while free != ZERO {
                let Some(&(i, bit)) = equation.terms().get(cursor) else {
                    break;
                };
                if i >= width {
                    break;
                }
                cursor += 1;
                diagram.charge(1)?;
                let pivot = &mut pivots[i];
                if pivot.active == ONE && pivot.terms().is_empty() {
                    continue;
                }
                let factor = diagram.apply(BooleanOp::And, bit, free)?;
                if factor == ZERO {
                    continue;
                }
                let used = diagram.apply(BooleanOp::And, factor, pivot.active)?;
                if used != ZERO && !pivot.terms().is_empty() {
                    equation.xor_scaled(pivot, used, diagram)?;
                }
                let selected = diagram.apply(BooleanOp::Xor, used, factor)?;
                if selected != ZERO {
                    // Newly selected guards are disjoint from all previous
                    // definitions of this multiplier. Store only its tail.
                    let remaining = &equation.terms()[cursor..];
                    diagram.charge(remaining.len())?;
                    // Merge the sorted tail in one charged pass instead of
                    // repeatedly shifting the pivot suffix for insertions.
                    let tail = BooleanRow::from_terms(ONE, remaining.iter().copied());
                    pivot.xor_scaled(&tail, selected, diagram)?;
                    pivot.active = diagram.apply(BooleanOp::Or, pivot.active, selected)?;
                    free = diagram.apply(BooleanOp::Xor, free, selected)?;
                }
            }

            if free != ZERO {
                for &(i, v) in equation
                    .terms()
                    .iter()
                    .rev()
                    .take_while(|&&(i, _)| i >= width)
                {
                    diagram.charge(1)?;
                    let value = diagram.apply(BooleanOp::And, free, v)?;
                    if value == ZERO {
                        continue;
                    }
                    // Residuals arrive in timing order. An out-of-order
                    // insertion searches twice and shifts the sorted suffix.
                    let row = &mut result[i - width];
                    let terms = row.terms();
                    if terms.last().is_some_and(|&(last, _)| last > c) {
                        diagram.charge(2 * (terms.len().ilog2() as usize + 1))?;
                        diagram.charge(terms.len() - terms.partition_point(|&(col, _)| col < c))?;
                    }
                    row.set(c, value);
                }
            }
            equation.truncate_columns(0);
        }
        BooleanRowSpace::new(result, diagram)
    }

    /// Select algebraic components after constraints have coupled their rows.
    /// Keep every physical and known-name column, including private kernels;
    /// only the temporary named solve omits components with no unknown name.
    fn named_component_rows<'a>(
        &mut self,
        available: &BooleanRowSpace,
        accepted: &'a BooleanRowSpace,
        unknown: &[&(String, usize)],
        width: usize,
    ) -> Result<(Vec<usize>, Vec<&'a BooleanRow>), BooleanResourceError> {
        let spaces = [available, accepted];
        let diagram = &mut self.topology.diagram;
        diagram.charge(unknown.len())?;
        diagram.charge(
            width
                .saturating_add(available.indexed_slot_count())
                .saturating_add(accepted.indexed_slot_count()),
        )?;
        let mut columns = vec![false; width];
        let mut seen = spaces.map(|space| vec![false; space.indexed_slot_count()]);
        let mut pending = Vec::new();
        let mut count = 0;
        let mut visit =
            |column: usize, pending: &mut Vec<_>| -> Result<usize, BooleanResourceError> {
                diagram.charge(1)?;
                if std::mem::replace(&mut columns[column], true) {
                    return Ok(0);
                }
                let mut added = 0;
                for (side, space) in spaces.iter().enumerate() {
                    for id in space.row_ids_with_column(column) {
                        diagram.charge(1)?;
                        if !std::mem::replace(&mut seen[side][id], true) {
                            pending.push((side, id));
                            added += 1;
                        }
                    }
                }
                Ok(added)
            };
        for (_, column) in unknown {
            count += visit(*column, &mut pending)?;
        }
        while count < available.len() + accepted.len() {
            let Some((side, id)) = pending.pop() else {
                break;
            };
            let row = spaces[side].row(id).expect("indexed row exists");
            for &(column, _) in row.terms() {
                count += visit(column, &mut pending)?;
            }
        }
        let [selected, kernel] = seen;
        Ok((
            selected
                .into_iter()
                .enumerate()
                .filter_map(|(id, yes)| yes.then_some(id))
                .collect(),
            kernel
                .into_iter()
                .enumerate()
                .filter(|&(_, yes)| yes)
                .map(|(id, _)| accepted.row(id).expect("accepted row exists"))
                .collect(),
        ))
    }

    fn named_terms(row: &BooleanRow, first: usize, end: usize) -> &[(usize, DecisionId)] {
        let terms = row.terms();
        &terms[terms.partition_point(|&(column, _)| column < first)
            ..terms.partition_point(|&(column, _)| column < end)]
    }

    /// Check pointwise independence of the named projection once. Row space
    /// elimination retains every active residual, even a row with no terms, so
    /// an empty space certifies full row rank without any physical witnesses
    /// or private identity matrix. Dependencies conservatively use the full
    /// reducer, which also handles restricted source domains.
    fn injective_projection(
        &mut self,
        basis: &[BooleanRow],
        first: usize,
        count: usize,
    ) -> Result<bool, BooleanResourceError> {
        if self.topology.domain != ONE {
            return Ok(false);
        }
        let diagram = &mut self.topology.diagram;
        diagram.charge(basis.len() + count)?;
        let mut projected = BooleanRowSpace::default();
        for row in basis {
            let terms = Self::named_terms(row, first, first + count);
            if terms.is_empty() && row.active != ZERO {
                return Ok(false);
            }
            diagram.charge(terms.len())?;
            projected.push(
                BooleanRow::from_terms(row.active, terms.iter().copied()),
                diagram,
            )?;
        }
        for column in first..first + count {
            projected.eliminate_column_sparse(column, diagram)?;
        }
        Ok(projected.is_empty())
    }

    /// Try a named-only reduction. Private tags record each source row's exact
    /// combination. An empty residual certifies that named projection is
    /// injective, so each full witness is the unique lift of its named row.
    /// Restricted source domains retain the full reducer until their
    /// off-domain coefficient convention is factored.
    fn injective_named_candidates(
        &mut self,
        available: &BooleanRowSpace,
        source_ids: &[usize],
        unknown: &[&(String, usize)],
        physical_columns: usize,
        first_tag: usize,
    ) -> Result<Option<Vec<Option<BooleanRow>>>, BooleanResourceError> {
        if self.topology.domain != ONE {
            return Ok(None);
        }
        self.topology
            .diagram
            .charge(source_ids.len() + first_tag - physical_columns)?;
        let mut unknown_columns = vec![false; first_tag - physical_columns];
        for (_, column) in unknown {
            unknown_columns[*column - physical_columns] = true;
        }
        let mut skeleton = Vec::with_capacity(source_ids.len());
        for &id in source_ids {
            let source = available.row(id).expect("selected row exists");
            let terms = Self::named_terms(source, physical_columns, first_tag);
            self.topology.diagram.charge(terms.len() + 1)?;
            let mut row = BooleanRow::from_terms(source.active, terms.iter().copied());
            row.set(first_tag + id, ONE);
            skeleton.push(row);
        }
        let mut remaining = BooleanRowSpace::new(skeleton, &mut self.topology.diagram)?;
        let mut named = BooleanRowSpace::default();
        for (_, column) in unknown {
            let pivot = remaining.eliminate_column_sparse(*column, &mut self.topology.diagram)?;
            if pivot.active != ZERO {
                named.reduce_column(*column, &pivot, &mut self.topology.diagram)?;
                named.push(pivot, &mut self.topology.diagram)?;
            }
        }
        if !remaining.is_empty() {
            return Ok(None);
        }
        let mut result = Vec::with_capacity(unknown.len());
        for (_, wanted) in unknown {
            let row = self.named_row(&named, *wanted)?;
            if row.active != ONE
                || Self::named_terms(&row, physical_columns, first_tag)
                    .iter()
                    .any(|&(column, _)| {
                        column != *wanted && unknown_columns[column - physical_columns]
                    })
            {
                result.push(None);
                continue;
            }
            let diagram = &mut self.topology.diagram;
            let mut full = BooleanRow::new(ONE);
            diagram.charge(row.terms().len())?;
            for &(column, scale) in row.terms() {
                if column >= first_tag {
                    full.xor_scaled(
                        available
                            .row(column - first_tag)
                            .expect("tagged row exists"),
                        scale,
                        diagram,
                    )?;
                }
            }
            // Exact lifts must retain raw named coefficients, including off-domain values.
            let full_named = Self::named_terms(&full, physical_columns, first_tag);
            let expected_named = Self::named_terms(&row, physical_columns, first_tag);
            diagram.charge(full_named.len() + expected_named.len())?;
            if full_named != expected_named {
                return Ok(None);
            }
            result.push(Some(full));
        }
        Ok(Some(result))
    }

    fn named_row(
        &mut self,
        named: &BooleanRowSpace,
        wanted: usize,
    ) -> Result<BooleanRow, BooleanResourceError> {
        let mut rows = Vec::new();
        for row in named.rows_with_column(wanted) {
            self.topology
                .diagram
                .charge(row.terms().len().saturating_add(1))?;
            rows.push(row.clone());
        }
        let mut row = eliminate_boolean_rows(&mut rows, &mut self.topology.diagram, |row, _| {
            Ok(row.get(wanted))
        })?;
        row.active = self
            .topology
            .diagram
            .constrain(row.active, self.topology.domain)?;
        self.topology.diagram.charge(row.terms().len())?;
        row.map_coefficients(|coefficient| {
            self.topology
                .diagram
                .constrain(coefficient, self.topology.domain)
        })?;
        Ok(row)
    }

    fn reclaim_readouts(
        &mut self,
        remaining: &mut BooleanRowSpace,
        pivots: &mut GuardedPivots,
        readouts: Vec<BooleanRow>,
        column_weights: Option<&[usize]>,
    ) -> Result<(), BooleanResourceError> {
        // Each accepted relation satisfies every later availability constraint.
        // Quotienting along its physical-then-known-name pivots therefore
        // commutes with those constraints. Retain its row to project witnesses
        // promoted by future constraint releases into the same named folds.
        for mut row in readouts {
            pivots.project(&mut row, &mut self.topology.diagram)?;
            self.topology.diagram.charge(row.terms().len())?;
            let columns = row
                .terms()
                .iter()
                .map(|&(column, _)| column)
                .collect::<Vec<_>>();
            // Only forward substitution consumes this basis; later insertions
            // need not rewrite older pivots.
            let (_, added) = pivots.insert_residual::<false>(
                row,
                columns.into_iter(),
                &mut self.topology.diagram,
            )?;
            for (column, active) in added {
                if let Some(weights) = column_weights {
                    remaining.eliminate_column_when_sparse_weighted(
                        column,
                        active,
                        weights,
                        &mut self.topology.diagram,
                    )?;
                } else {
                    // The named pivot was already retired. Substitute the
                    // accepted equation into affected witnesses only. Its
                    // support contains no other unknown names.
                    let pivot = pivots
                        .rows
                        .row(pivots.owners[&column])
                        .expect("live accepted pivot");
                    remaining.reduce_column(column, pivot, &mut self.topology.diagram)?;
                }
            }
        }
        Ok(())
    }

    /// Availability restrictions and kernel reduction can change a witness
    /// without changing its dual tag. Check the actual arms before publication.
    fn check_crossing_readout(
        &mut self,
        zx: &ZXGraph,
        row: &BooleanRow,
        name: &str,
        position: IVec3,
        axis: Pauli,
    ) -> Result<(), BlockGraphError> {
        let unavailable = || StabilizerError::MeasurementSurfaceUnavailable {
            mvar: name.to_owned(),
        };
        let node = zx.node_at(position).ok_or_else(unavailable)?;
        self.topology
            .diagram
            .charge(zx.neighbor_ids(node.id).len() + 1)?;
        for (component, expected) in [(axis, ONE), (axis.flip(), ZERO)] {
            let mut support = ZERO;
            for (column, pauli) in zx.readout_components(node.id, component) {
                if let Some(bit) = original_readout_bit(zx, &self.columns, column, pauli) {
                    support = self.topology.diagram.apply(
                        BooleanOp::Or,
                        support,
                        self.coordinates.get(row, bit),
                    )?;
                }
            }
            if self
                .topology
                .diagram
                .constrain(support, self.topology.domain)?
                != expected
            {
                return Err(unavailable().into());
            }
        }
        Ok(())
    }

    fn independent_readouts(
        &mut self,
        rows: Vec<BooleanRow>,
        physical_columns: usize,
        names: &[(String, usize)],
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        // Eliminate through the tags as well. A tag-only pivot records an
        // exact dependency which physical-only reduction would discard.
        let prefix = reduce_boolean_rows(
            rows,
            0..physical_columns + names.len(),
            &mut self.topology.diagram,
        )?;
        if let Some(relation) = prefix.iter().find(|row| {
            row.terms()
                .first()
                .is_some_and(|&(column, _)| column >= physical_columns)
        }) {
            let labels = relation
                .terms()
                .iter()
                .map(|&(column, _)| names[column - physical_columns].0.clone())
                .collect();
            return Err(StabilizerError::DependentCrossingReadouts { labels }.into());
        }
        Ok(prefix)
    }

    /// Shadowed faces can turn straight crossings into linear coordinates.
    /// On failure, check the transpose of that constant named projection for
    /// the same dependence as an explicit crossing. A missing column alone
    /// is still an unavailable parity.
    fn diagnose_linear_crossings(
        &mut self,
        zx: &ZXGraph,
        basis: &[BooleanRow],
        names: &[(String, usize)],
    ) -> Result<(), BlockGraphError> {
        self.charge_row_copy(basis)?;
        let mut closed = basis.to_vec();
        self.exclude_outputs(&mut closed, zx)?;
        let mut rows = vec![BooleanRow::default(); names.len()];
        let first = self.columns.len() * 2;
        self.topology.diagram.charge(closed.len() + names.len())?;
        for (index, row) in closed.iter().enumerate() {
            if row.active != ONE {
                return Ok(());
            }
            let terms = Self::named_terms(row, first, first + names.len());
            self.topology.diagram.charge(terms.len())?;
            for &(column, value) in terms {
                if value != ONE {
                    return Ok(());
                }
                rows[column - first].set(index, ONE);
            }
        }
        let mut prefix = Vec::new();
        let measures = zx
            .action_graph()
            .ordered_nodes()
            .filter_map(|action| match action.action {
                Action::Measure { target, .. } => Some(target),
                _ => None,
            });
        for (i, (mut row, target)) in rows.into_iter().zip(measures).enumerate() {
            if let MeasureTarget::Node(pos) = target
                && zx.node_at(pos).is_some_and(|node| {
                    let neighbors = zx.neighbor_ids(node.id);
                    matches!(node.kind, NodeKind::X | NodeKind::Z)
                        && neighbors.len() >= 2
                        && neighbors
                            .iter()
                            .any(|&other| zx.nodes()[other].pos.z == pos.z)
                })
                && !row.terms().is_empty()
            {
                row.set(closed.len() + i, ONE);
                prefix.push(row);
            }
        }
        if prefix.len() > 1 {
            self.independent_readouts(prefix, closed.len(), names)?;
        }
        Ok(())
    }

    /// A first readable row can collide with another reader. Try the
    /// preferred representatives together first. On a collision use shortest
    /// augmenting paths to exchange earlier choices without losing rank.
    fn select_crossing_readouts(
        &mut self,
        selected: Vec<BooleanRow>,
        physical_columns: usize,
        names: &[(String, usize)],
        alternatives: impl Fn(&mut Self, usize) -> Result<Vec<BooleanRow>, BlockGraphError>,
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        self.charge_row_copy(&selected)?;
        let error = match self.independent_readouts(selected.clone(), physical_columns, names) {
            Err(
                error @ BlockGraphError::Stabilizer(StabilizerError::DependentCrossingReadouts {
                    ..
                }),
            ) => error,
            other => return other,
        };
        let mut chosen = Vec::new();
        for (index, preferred) in selected.into_iter().enumerate() {
            self.charge_row_copy(&chosen)?;
            let pivots = self.independent_readouts(chosen.clone(), physical_columns, names)?;
            let mut queue = std::collections::VecDeque::from([index]);
            let mut parent = vec![None; index + 1];
            let mut preferred = Some(preferred);
            'search: loop {
                let Some(mut reader) = queue.pop_front() else {
                    return Err(error);
                };
                let mut candidates = Vec::new();
                if let Some(row) = preferred.take() {
                    candidates.push(row);
                }
                candidates.extend(alternatives(self, reader)?);
                for mut row in candidates {
                    self.topology
                        .diagram
                        .charge(row.terms().len() + pivots.len())?;
                    let mut residual = row.clone();
                    for pivot in &pivots {
                        let bit = residual.get(pivot.terms()[0].0);
                        residual.xor_scaled(pivot, bit, &mut self.topology.diagram)?;
                    }
                    if residual
                        .terms()
                        .first()
                        .is_some_and(|&(column, _)| column < physical_columns)
                    {
                        while reader != index {
                            chosen[reader] = row;
                            (reader, row) = parent[reader].take().expect("queued exchange");
                        }
                        chosen.push(row);
                        break 'search;
                    }
                    // The remaining tags identify exactly the readers
                    // this candidate could replace in the current span.
                    for &(tag, _) in residual.terms() {
                        let displaced = tag - physical_columns;
                        if displaced != index && displaced != reader && parent[displaced].is_none()
                        {
                            self.topology.diagram.charge(row.terms().len())?;
                            parent[displaced] = Some((reader, row.clone()));
                            queue.push_back(displaced);
                        }
                    }
                }
            }
        }
        self.independent_readouts(chosen, physical_columns, names)
    }

    /// A crossing centre is an OR of arm support, not a linear Pauli column.
    /// Select one isolated readable representative per record from the
    /// composed relation, then use their dual coordinates through the same
    /// causal planner.
    fn crossing_readout_coordinates(
        &mut self,
        mut rows: Vec<BooleanRow>,
        zx: &ZXGraph,
        names: &[(String, usize)],
        crossing: &str,
    ) -> Result<Vec<BooleanRow>, BlockGraphError> {
        let physical_columns = self.columns.len() * 2;
        for row in &mut rows {
            row.truncate_columns(physical_columns);
        }
        // Isolation is linear only for a constant correlation table.
        // Conditional crossing presentations still require a symbolic chooser;
        // never replace their coefficients with one representative branch.
        if self.local.values().any(|variants| variants.len() != 1)
            || rows
                .iter()
                .any(|row| row.active != ONE || row.terms().iter().any(|&(_, bit)| bit != ONE))
        {
            return Err(StabilizerError::MeasurementSurfaceUnavailable {
                mvar: crossing.to_owned(),
            }
            .into());
        }
        rows = reduce_boolean_rows(rows, 0..physical_columns, &mut self.topology.diagram)?;
        // Closing a path through another reader can cancel every incident arm.
        // Select representatives in the closed space, retaining the full space
        // separately for terminal frames and logical readouts.
        self.charge_row_copy(&rows)?;
        let mut closed = rows.clone();
        self.exclude_outputs(&mut closed, zx)?;
        let mut packed_columns = crate::FxHashMap::default();
        for row in &closed {
            crate::CancellationToken::checkpoint()?;
            self.topology.diagram.charge(row.terms().len())?;
            for &(column, _) in row.terms() {
                let next = packed_columns.len();
                packed_columns.entry(column).or_insert(next);
            }
        }
        super::stabilizer::SearchBudget::with_limits(self.limits).check_matrix(
            closed.len().saturating_mul(2),
            packed_columns.len(),
            closed.len().saturating_add(1),
            closed.len(),
        )?;
        self.topology.diagram.charge(
            closed
                .len()
                .saturating_mul(packed_columns.len().div_ceil(512).saturating_mul(16)),
        )?;
        // X-only storage preserves XOR and bit queries; these are not Pauli factors.
        let mut packed = Vec::with_capacity(closed.len());
        for row in &closed {
            crate::CancellationToken::checkpoint()?;
            self.topology
                .diagram
                .charge(row.terms().len().saturating_add(1))?;
            packed.push(crate::PauliString::from_terms(
                packed_columns.len(),
                row.terms()
                    .iter()
                    .map(|&(column, _)| (packed_columns[&column], Pauli::X)),
            ));
        }
        let mapped = |columns: &BTreeMap<_, _>, coordinates: &SurfaceCoordinates, column, axis| {
            let original = original_readout_bit(zx, columns, column, axis)?;
            let compact = coordinates.bit(original)?;
            packed_columns
                .get(&compact)
                .map(|&column| (column, Pauli::X))
        };
        let mut selected = Vec::new();
        for (name, coordinate) in names {
            let combination = readable_representative(
                zx,
                &packed,
                name,
                |c, a| mapped(&self.columns, &self.coordinates, c, a),
                &mut self.topology.diagram,
            )?;
            let mut row = BooleanRow::default();
            for index in combination.iter_ones() {
                row.xor_scaled(&closed[index], ONE, &mut self.topology.diagram)?;
            }
            row.set(*coordinate, ONE);
            selected.push(row);
        }
        let mut prefix =
            self.select_crossing_readouts(selected, physical_columns, names, |space, reader| {
                let (name, coordinate) = &names[reader];
                let choices = readable_choices(
                    zx,
                    &packed,
                    name,
                    |c, a| mapped(&space.columns, &space.coordinates, c, a),
                    &mut space.topology.diagram,
                    true,
                )?;
                choices
                    .into_iter()
                    .map(|combination| {
                        let mut row = BooleanRow::default();
                        for i in combination.iter_ones() {
                            row.xor_scaled(&closed[i], ONE, &mut space.topology.diagram)?;
                        }
                        row.set(*coordinate, ONE);
                        Ok(row)
                    })
                    .collect()
            })?;
        // Complete with physical directions independent of the named prefix.
        // These new basis vectors carry no original readable-value identity.
        self.topology.diagram.charge(rows.len())?;
        for row in &mut rows {
            self.topology.diagram.charge(prefix.len())?;
            for named in &prefix {
                let column = named
                    .terms()
                    .first()
                    .expect("reduced named prefix excludes zero rows")
                    .0;
                row.xor_scaled(named, row.get(column), &mut self.topology.diagram)?;
            }
            row.truncate_columns(physical_columns);
        }
        prefix.extend(reduce_boolean_rows(
            rows,
            0..physical_columns,
            &mut self.topology.diagram,
        )?);
        Ok(prefix)
    }

    #[cfg(test)]
    fn check_readout_budget<'a>(
        &mut self,
        pending: impl IntoIterator<Item = &'a mut BooleanRow>,
    ) -> Result<(), BlockGraphError> {
        self.check_readout_roots(pending.into_iter().flat_map(BooleanRow::decisions_mut))
    }

    /// Terminal elimination owns the entire witness frontier. Retire dead
    /// row operations before walking their Boolean coefficients as GC roots.
    fn check_terminal_roots<'a, const S: usize, const R: usize>(
        &mut self,
        mut spaces: [&'a mut BooleanRowSpace; S],
        mut rows: [&'a mut [BooleanRow]; R],
        extra: impl Iterator<Item = &'a mut DecisionId>,
    ) -> Result<(), BlockGraphError> {
        let collect = self.collection_due();
        if collect || self.topology.diagram.witness_compaction_due() {
            self.topology.diagram.compact_witnesses(
                &mut spaces,
                rows.iter_mut().flat_map(|rows| rows.iter_mut()),
            )?;
        }
        if collect {
            self.collect_readout_roots(
                spaces
                    .into_iter()
                    .flat_map(BooleanRowSpace::decisions_mut)
                    .chain(
                        rows.into_iter()
                            .flatten()
                            .flat_map(BooleanRow::decisions_mut),
                    )
                    .chain(extra),
            )?;
        }
        self.check_budget()
    }

    fn collection_due(&self) -> bool {
        let allocated = self.topology.diagram.nodes().len();
        allocated > self.next_readout_collection || allocated > self.limits.max_witness_nodes
    }

    fn check_readout_roots<'a>(
        &mut self,
        pending: impl IntoIterator<Item = &'a mut DecisionId>,
    ) -> Result<(), BlockGraphError> {
        if self.collection_due() {
            self.collect_readout_roots(pending)?;
        }
        self.check_budget()
    }

    fn collect_readout_roots<'a>(
        &mut self,
        pending: impl IntoIterator<Item = &'a mut DecisionId>,
    ) -> Result<(), BlockGraphError> {
        let mut pending = pending
            .into_iter()
            .map(|root| {
                self.topology.diagram.charge(1)?;
                Ok(root)
            })
            .collect::<Result<Vec<_>, BooleanResourceError>>()?;
        let rows = self
            .rows
            .iter()
            .map(|row| row.terms().len() + 1)
            .sum::<usize>();
        let surfaces = self
            .surfaces
            .iter()
            .map(|surface| {
                let folds = match &surface.kind {
                    GuardedSurfaceKind::Readout { folds, .. } => folds.len(),
                    GuardedSurfaceKind::OutputFrame { folds, .. } => folds.len(),
                    GuardedSurfaceKind::LogicalReadout => 0,
                };
                surface.row.terms().len() + 1 + surface.feedbacks.len() + folds
            })
            .sum::<usize>();
        let local = self.local.values().map(Vec::len).sum::<usize>();
        self.topology.diagram.charge(
            self.topology
                .diagram
                .nodes()
                .len()
                .saturating_add(self.topology.decision_root_count())
                .saturating_add(rows)
                .saturating_add(surfaces)
                .saturating_add(self.topology.diagram.witness_collection_work())
                .saturating_add(local),
        )?;
        let coefficients = self
            .rows
            .iter_mut()
            .flat_map(BooleanRow::decisions_mut)
            .chain(pending.iter_mut().map(|root| &mut **root));
        let surfaces = self
            .surfaces
            .iter_mut()
            .flat_map(GuardedSurface::decisions_mut);
        let local = self
            .local
            .values_mut()
            .flatten()
            .map(|local| &mut local.guard);
        self.topology
            .collect_garbage(coefficients.chain(surfaces).chain(local));
        self.next_readout_collection = next_readout_collection(
            self.topology.diagram.nodes().len(),
            self.limits.max_witness_nodes,
        );
        Ok(())
    }

    fn check_budget(&self) -> Result<(), BlockGraphError> {
        crate::CancellationToken::checkpoint()?;
        let observed = self.topology.diagram.nodes().len();
        if observed > self.limits.max_witness_nodes {
            Err(StabilizerError::ResourceLimited {
                phase: "guarded readout coefficients",
                observed,
                limit: self.limits.max_witness_nodes,
            }
            .into())
        } else {
            Ok(())
        }
    }

    fn measurement_component(
        target: MeasureTarget,
        axis: Pauli,
        zx: &ZXGraph,
    ) -> Result<(SurfaceColumn, Pauli), BlockGraphError> {
        let column = zx.measurement_column(&target).ok_or_else(|| {
            StabilizerError::MeasurementSurfaceUnavailable {
                mvar: format!("{target:?}"),
            }
        })?;
        Ok(if column < zx.nodes().len() {
            (SurfaceColumn::Node(zx.nodes()[column].pos.to_array()), axis)
        } else {
            let edge = zx.edge_by_id(column);
            (SurfaceColumn::of_zx_edge(zx, edge), edge.source_pauli(axis))
        })
    }

    /// The raw center is a linear projection of an incident arm. Only a
    /// degree-zero variant owns an independent center coordinate. Crossing
    /// support is reconstructed after evaluating the arms, never XORed here.
    fn component_terms(&self, column: SurfaceColumn, axis: Pauli) -> Vec<(usize, DecisionId)> {
        self.original_component_terms(column, axis)
            .into_iter()
            .filter_map(|(original, guard)| self.coordinates.bit(original).map(|bit| (bit, guard)))
            .collect()
    }

    fn original_component_terms(
        &self,
        column: SurfaceColumn,
        axis: Pauli,
    ) -> Vec<(usize, DecisionId)> {
        let offset = usize::from(axis == Pauli::Z);
        let SurfaceColumn::Node(position) = column else {
            return vec![(2 * self.columns[&column] + offset, ONE)];
        };
        self.local[&position]
            .iter()
            .filter_map(|variant| {
                let node = variant.zx.nodes()[variant.node];
                let arm = variant.zx.neighbor_edges(variant.node).next();
                if arm.is_some()
                    && matches!(node.kind, NodeKind::X | NodeKind::Z)
                    && node.kind.cross_pauli() == axis
                {
                    return None;
                }
                let key = arm.map_or(SurfaceColumn::Node(position), |(neighbor, _)| {
                    SurfaceColumn::Edge(position, variant.zx.nodes()[neighbor].pos.to_array())
                });
                Some((2 * self.columns[&key] + offset, variant.guard))
            })
            .collect()
    }

    fn node_components(&self, position: [i32; 3]) -> [Vec<(usize, DecisionId)>; 2] {
        [Pauli::X, Pauli::Z].map(|axis| self.component_terms(SurfaceColumn::Node(position), axis))
    }

    fn component(&self, row: &BooleanRow, column: SurfaceColumn, axis: Pauli) -> DecisionId {
        let index = self.columns[&column];
        self.coordinates
            .get(row, 2 * index + usize::from(axis == Pauli::Z))
    }

    // Substitute later equations into earlier ones, preserving triangularity.
    // The frame DAG already compensates each later boundary coordinate, so
    // the expanded row stays identical, including prepared-resource terms.
    fn shorten_output_rows(
        &mut self,
        rows: &mut [BooleanRow],
        axes: &[(IVec3, usize, bool)],
        basis: &mut [BooleanRow],
    ) -> Result<(), BlockGraphError> {
        #[cfg(test)]
        if tests::KEEP_OUTPUT_ROWS.get() {
            return Ok(());
        }
        let diagram = &mut self.topology.diagram;
        diagram.charge(
            axes.len()
                .saturating_add(self.columns.len().saturating_mul(2))
                .saturating_add(rows.len()),
        )?;
        let ports = axes.iter().filter(|p| p.2).map(|p| p.0).collect::<Vec<_>>();
        let mut next = vec![None; 2 * self.columns.len()];
        let mut candidates = vec![None; rows.len()];
        let mut end = rows.len();
        while end > 0 {
            let mut start = end - 1;
            if start > 0 && ports[start - 1] == ports[start] {
                start -= 1;
            }
            for i in start..end {
                let row = &rows[i];
                if row.active != ONE || row.terms().len() < 16 {
                    continue;
                }
                diagram.charge(row.terms().len())?;
                let mut common = BTreeMap::<usize, usize>::new();
                for &(col, _) in row.terms() {
                    if let Some(j) = next[col] {
                        *common.entry(j).or_default() += 1;
                    }
                }
                if let Some((&j, _)) = common
                    .iter()
                    .filter(|&(_, &n)| n >= 8)
                    .max_by_key(|&(j, n)| (*n, std::cmp::Reverse(*j)))
                {
                    candidates[i] = Some(j);
                }
            }
            for row in &rows[start..end] {
                diagram.charge(row.terms().len())?;
                for &(col, _) in row.terms() {
                    next[col] = Some(start);
                }
            }
            end = start;
        }
        for (i, j) in candidates.into_iter().enumerate() {
            let Some(mut j) = j else { continue };
            self.check_readout_roots(
                rows.iter_mut()
                    .chain(basis.iter_mut())
                    .flat_map(BooleanRow::decisions_mut),
            )?;
            let diagram = &mut self.topology.diagram;
            let port = ports[j];
            while j < rows.len() && ports[j] == port {
                let (earlier, later) = rows.split_at_mut(j);
                let row = &mut earlier[i];
                let other = &later[0];
                j += 1;
                if other.active != ONE
                    || other.terms().len() < 8
                    || other.terms().len() >= 2 * row.terms().len()
                {
                    continue;
                }
                let mut factors = vec![ONE];
                let search = row.terms().len().max(1).ilog2() as usize + 1;
                for &(col, v) in other.terms() {
                    diagram.charge(1)?;
                    if v == ONE {
                        diagram.charge(search)?;
                        let q = row.get(col);
                        if q != ZERO && !factors.contains(&q) {
                            factors.push(q);
                            if factors.len() == 8 {
                                break;
                            }
                        }
                    }
                }
                let mut best = None;
                let mut cost = row.terms().len();
                for factor in factors {
                    // Only exact cancellations and newly occupied columns
                    // change the cost. Build XOR decisions for the winner once.
                    diagram.charge(row.terms().len() + other.terms().len())?;
                    let mut trial = row.terms().len();
                    let mut left = row.terms().iter().peekable();
                    for &(col, value) in other.terms() {
                        while left.peek().is_some_and(|&&(c, _)| c < col) {
                            left.next();
                        }
                        let term = diagram.apply(BooleanOp::And, factor, value)?;
                        if let Some(&(_, current)) = left.next_if(|&&(c, _)| c == col) {
                            trial -= usize::from(current == term);
                        } else {
                            trial += usize::from(term != ZERO);
                        }
                    }
                    if trial < cost {
                        cost = trial;
                        best = Some(factor);
                    }
                }
                if let Some(factor) = best {
                    row.xor_scaled(other, factor, diagram)?;
                }
            }
        }
        Ok(())
    }

    fn index_output_axes(
        &mut self,
        outputs: &[(IVec3, usize, bool)],
    ) -> Result<BTreeMap<usize, Vec<(usize, DecisionId)>>, BooleanResourceError> {
        self.topology.diagram.charge(outputs.len())?;
        let mut columns = BTreeMap::<usize, Vec<(usize, DecisionId)>>::new();
        for (index, &(port, axis, active)) in outputs.iter().enumerate() {
            if !active {
                continue;
            }
            self.topology
                .diagram
                .charge(self.local[&port.to_array()].len())?;
            let terms = self.component_terms(
                SurfaceColumn::Node(port.to_array()),
                [Pauli::X, Pauli::Z][axis],
            );
            self.topology.diagram.charge(terms.len())?;
            for (column, weight) in terms {
                if weight != ZERO {
                    columns.entry(column).or_default().push((index, weight));
                }
            }
        }
        Ok(columns)
    }

    fn output_folds(
        &mut self,
        row: &BooleanRow,
        index: usize,
        outputs: &[(IVec3, usize, bool)],
        columns: &BTreeMap<usize, Vec<(usize, DecisionId)>>,
    ) -> Result<Vec<(IVec3, PauliBasis, DecisionId)>, BooleanResourceError> {
        if index + 1 == outputs.len() {
            return Ok(Vec::new());
        }
        // Probe the smaller support, keeping column order on either path.
        let scan_row = row.terms().len() <= columns.len();
        let probes = if scan_row {
            row.terms().len()
        } else {
            columns.len()
        };
        let width = row.terms().len().max(columns.len()).max(1);
        self.topology
            .diagram
            .charge(probes.saturating_mul(width.ilog2() as usize + 1))?;
        let mut values = BTreeMap::new();
        let mut accumulate = |coefficient, candidates: &[(usize, DecisionId)]| {
            self.topology.diagram.charge(candidates.len())?;
            for &(later, weight) in candidates {
                if later <= index {
                    continue;
                }
                let term = self
                    .topology
                    .diagram
                    .apply(BooleanOp::And, weight, coefficient)?;
                if term == ZERO {
                    continue;
                }
                self.topology
                    .diagram
                    .charge(values.len().max(1).ilog2() as usize + 1)?;
                let value = values.entry(later).or_insert(ZERO);
                *value = self.topology.diagram.apply(BooleanOp::Xor, *value, term)?;
            }
            Ok::<_, BooleanResourceError>(())
        };
        if scan_row {
            for &(column, coefficient) in row.terms() {
                if let Some(candidates) = columns.get(&column) {
                    accumulate(coefficient, candidates)?;
                }
            }
        } else {
            for (&column, candidates) in columns {
                let coefficient = row.get(column);
                if coefficient != ZERO {
                    accumulate(coefficient, candidates)?;
                }
            }
        }
        self.topology.diagram.charge(values.len())?;
        let mut folds = Vec::new();
        for (later, value) in values {
            let guard = self
                .topology
                .diagram
                .apply(BooleanOp::And, row.active, value)?;
            if guard != ZERO {
                let (port, axis, _) = outputs[later];
                folds.push((
                    port,
                    if axis == 0 {
                        PauliBasis::Z
                    } else {
                        PauliBasis::X
                    },
                    guard,
                ));
            }
        }
        Ok(folds)
    }

    fn fill_selective(
        &mut self,
        rows: &mut Vec<BooleanRow>,
        resolved: &BTreeSet<[i32; 3]>,
    ) -> Result<(), BooleanResourceError> {
        if resolved.is_empty() {
            return Ok(());
        }
        let mut indexed = BooleanRowSpace::new(std::mem::take(rows), &mut self.topology.diagram)?;
        self.fill_selective_indexed(&mut indexed, resolved)?;
        *rows = indexed.into_rows(&mut self.topology.diagram)?;
        Ok(())
    }

    fn fill_selective_indexed(
        &mut self,
        indexed: &mut BooleanRowSpace,
        resolved: &BTreeSet<[i32; 3]>,
    ) -> Result<(), BooleanResourceError> {
        self.topology.diagram.charge(self.topology.resolves.len())?;
        for index in 0..self.topology.resolves.len() {
            let (position, _) = self.topology.resolves[index];
            if !resolved.contains(&position.to_array()) {
                continue;
            }
            self.fill_selective_site(indexed, index)?;
        }
        Ok(())
    }

    fn fill_selective_site(
        &mut self,
        indexed: &mut BooleanRowSpace,
        index: usize,
    ) -> Result<(), BooleanResourceError> {
        let terms = self.fill_terms(index)?;
        indexed.eliminate_linear(&terms, &mut self.topology.diagram)?;
        Ok(())
    }

    fn fill_terms(
        &mut self,
        index: usize,
    ) -> Result<Vec<(usize, DecisionId)>, BooleanResourceError> {
        let (position, selector) = self.topology.resolves[index];
        let selector = if self.native_gauges.is_some() {
            ONE
        } else {
            selector
        };
        let NodeKind::Selective(kind) = self.local[&position.to_array()][0]
            .zx
            .node_at(position)
            .expect("local selective view retains its center node")
            .kind
        else {
            unreachable!("selective fill positions name selective nodes")
        };
        let low = Pauli::from(kind.pauli_if_false());
        let high = Pauli::from(kind.pauli_if_true());
        let mut weights = [ZERO; 2];
        for (weight, axis) in weights.iter_mut().zip([Pauli::Z, Pauli::X]) {
            *weight = match (low & axis, high & axis) {
                (false, false) => ZERO,
                (true, true) => ONE,
                (false, true) => selector,
                (true, false) => self.topology.diagram.negate(selector)?,
            };
        }
        // This also fills the terminal source basis. Preserve its reference
        // sector, just as for seam composition; resource rows are not neutral.
        let mut terms = Vec::new();
        for (components, weight) in self
            .node_components(position.to_array())
            .into_iter()
            .zip(weights)
        {
            for (column, guard) in components {
                terms.push((
                    column,
                    self.topology.diagram.apply(BooleanOp::And, guard, weight)?,
                ));
            }
        }
        Ok(terms)
    }

    fn feedback_anchor(&self, target: &crate::FeedbackTarget) -> [i32; 3] {
        // Branch validation forbids feedback on a branch-owned block or pipe.
        self.topology
            .source
            .get_endpoint_block(target.target)
            .expect("validated feedback endpoint has a common owner")
            .pos()
            .to_array()
    }

    fn feedback_coefficient(
        &mut self,
        row: &BooleanRow,
        targets: &[crate::FeedbackTarget],
    ) -> Result<DecisionId, BooleanResourceError> {
        self.topology.diagram.charge(targets.len())?;
        let mut result = ZERO;
        for target in targets {
            let variants = &self.local[&self.feedback_anchor(target)];
            self.topology.diagram.charge(variants.len())?;
            let mut value = ZERO;
            for variant in variants {
                let edge = variant
                    .zx
                    .feedback_edge(target)
                    .expect("validated feedback wire");
                let column = SurfaceColumn::of_zx_edge(&variant.zx, edge);
                let bits = [
                    self.component(row, column, Pauli::X),
                    self.component(row, column, Pauli::Z),
                ];
                let pauli = Pauli::from(target.pauli);
                let x = if pauli & Pauli::Z { bits[0] } else { ZERO };
                let z = if pauli & Pauli::X { bits[1] } else { ZERO };
                let term = self.topology.diagram.apply(BooleanOp::Xor, x, z)?;
                let term = self
                    .topology
                    .diagram
                    .apply(BooleanOp::And, variant.guard, term)?;
                value = self.topology.diagram.apply(BooleanOp::Or, value, term)?;
            }
            result = self.topology.diagram.apply(BooleanOp::Xor, result, value)?;
        }
        self.topology
            .diagram
            .apply(BooleanOp::And, row.active, result)
    }

    fn feedback_support(
        &self,
        target: &crate::FeedbackTarget,
        variant: &SurfaceTopology,
    ) -> Result<Vec<usize>, BlockGraphError> {
        Ok(self
            .original_feedback_support(target, variant)?
            .into_iter()
            .filter_map(|bit| self.coordinates.bit(bit))
            .collect())
    }

    fn original_feedback_support(
        &self,
        target: &crate::FeedbackTarget,
        variant: &SurfaceTopology,
    ) -> Result<Vec<usize>, BlockGraphError> {
        let edge =
            variant
                .zx
                .feedback_edge(target)
                .ok_or(StabilizerError::FeedbackTargetWithoutWire {
                    target: target.target,
                    pauli: target.pauli,
                })?;
        let column = SurfaceColumn::of_zx_edge(&variant.zx, edge);
        Ok(Pauli::from(target.pauli)
            .flip()
            .iter_xz()
            .map(|axis| 2 * self.columns[&column] + usize::from(axis == Pauli::Z))
            .collect())
    }

    fn index_feedbacks(
        &mut self,
        actions: &[Action],
    ) -> Result<HashMap<usize, Vec<usize>>, BlockGraphError> {
        self.topology.diagram.charge(actions.len())?;
        let mut columns = HashMap::<usize, Vec<usize>>::new();
        for (ordinal, action) in actions.iter().enumerate() {
            let Action::Feedback { targets, .. } = action else {
                continue;
            };
            self.topology.diagram.charge(targets.len())?;
            for target in targets {
                let variants = &self.local[&self.feedback_anchor(target)];
                self.topology.diagram.charge(variants.len())?;
                for variant in variants {
                    let support = self.feedback_support(target, variant)?;
                    self.topology.diagram.charge(support.len())?;
                    for column in support {
                        let ordinals = columns.entry(column).or_default();
                        if ordinals.last() != Some(&ordinal) {
                            ordinals.push(ordinal);
                        }
                    }
                }
            }
        }
        Ok(columns)
    }

    fn feedbacks<const INDEXED: bool>(
        &mut self,
        row: &BooleanRow,
        actions: &[Action],
        columns: &HashMap<usize, Vec<usize>>,
    ) -> Result<Vec<(u32, DecisionId)>, BooleanResourceError> {
        let ordinals = if INDEXED {
            self.topology.diagram.charge(row.terms().len())?;
            let mut ordinals = BTreeSet::new();
            for &(column, _) in row.terms() {
                if let Some(candidates) = columns.get(&column) {
                    self.topology.diagram.charge(candidates.len())?;
                    ordinals.extend(candidates.iter().copied());
                }
            }
            ordinals.into_iter().collect::<Vec<_>>()
        } else {
            // The unreclaimed planner retains the full action scan as an
            // independent oracle for physical feedback incidence.
            self.topology.diagram.charge(actions.len())?;
            (0..actions.len()).collect()
        };
        let mut feedbacks = Vec::new();
        for ordinal in ordinals {
            let Action::Feedback { targets, condition } = &actions[ordinal] else {
                continue;
            };
            let coefficient = self.feedback_coefficient(row, targets)?;
            let condition = condition
                .as_ref()
                .map_or(ONE, |expr| self.topology.condition(expr));
            let coefficient =
                self.topology
                    .diagram
                    .apply(BooleanOp::And, coefficient, condition)?;
            if coefficient != ZERO {
                feedbacks.push((ordinal as u32, coefficient));
            }
        }
        Ok(feedbacks)
    }

    fn materialize_row(
        &self,
        row: &BooleanRow,
        zx: &ZXGraph,
        evaluate: impl Fn(DecisionId) -> bool,
    ) -> crate::PauliString {
        materialize_row(
            self.columns.iter().map(|(&column, &index)| (column, index)),
            &self.coordinates,
            row,
            zx,
            evaluate,
        )
    }

    pub(crate) fn compact_relation(
        &self,
        zx: &ZXGraph,
        boundary_width: usize,
        evaluate: impl Fn(DecisionId) -> bool,
    ) -> Result<Option<super::modular::CompactSurfaceRelation>, BlockGraphError> {
        if zx.stabilizer_phase_basis.get().is_some() {
            return Ok(None);
        }
        let mut packed = HashMap::new();
        let mut queries = Vec::with_capacity(zx.total_ids());
        for column in 0..zx.total_ids() {
            crate::CancellationToken::checkpoint()?;
            queries.push([Pauli::X, Pauli::Z].map(|axis| {
                let original = original_readout_bit(zx, &self.columns, column, axis)?;
                let coordinate = self.coordinates.bit(original)?;
                let next = packed.len();
                Some(*packed.entry(coordinate).or_insert(next))
            }));
        }
        let width = packed.len();
        let count = self.rows.iter().filter(|row| evaluate(row.active)).count();
        // Retain packed rows and port-width results while replay holds the
        // expected original row, its accumulator, and one local source row.
        let words = count
            .checked_mul(width.div_ceil(64))
            .and_then(|words| {
                count
                    .checked_mul(boundary_width.div_ceil(512).checked_mul(16)?)?
                    .checked_add(words)
            })
            .and_then(|words| {
                zx.total_ids()
                    .div_ceil(512)
                    .checked_mul(if count == 0 { 0 } else { 48 })?
                    .checked_add(words)
            });
        if words.is_none_or(|words| words > self.limits.max_matrix_words) {
            return Err(StabilizerError::ResourceLimited {
                phase: "compact certificate matrix words",
                observed: words.unwrap_or(usize::MAX),
                limit: self.limits.max_matrix_words,
            }
            .into());
        }
        let mut rows = Vec::with_capacity(count);
        for source in self.rows.iter().filter(|row| evaluate(row.active)) {
            crate::CancellationToken::checkpoint()?;
            let mut row = super::CoeffVec::zeros(width);
            for &(column, value) in source.terms() {
                if evaluate(value) {
                    let Some(&column) = packed.get(&column) else {
                        return Ok(None);
                    };
                    row.set_bit(column, true);
                }
            }
            if row.iter_ones().next().is_some() {
                rows.push(row);
            }
        }
        Ok(Some(super::modular::CompactSurfaceRelation {
            rows,
            queries,
            width,
        }))
    }

    pub(crate) fn materialize_relation(
        &self,
        zx: &ZXGraph,
        evaluate: impl Fn(DecisionId) -> bool,
    ) -> Vec<crate::PauliString> {
        self.rows
            .iter()
            .filter(|row| evaluate(row.active))
            .map(|row| self.materialize_row(row, zx, &evaluate))
            .filter(|row| !row.is_identity())
            .collect()
    }

    #[cfg(test)]
    fn evaluate(
        &self,
        zx: &ZXGraph,
        variables: &HashMap<String, bool>,
    ) -> Vec<crate::PhasedPauliString> {
        let evaluate = |bit| self.topology.evaluate_source(bit, |name| variables[name]);
        self.rows
            .iter()
            .filter(|row| evaluate(row.active))
            .map(|row| {
                let paulis = self.materialize_row(row, zx, evaluate);
                let phase = zx.stabilizer_row_phases(std::slice::from_ref(&paulis))[0];
                crate::PhasedPauliString::new(paulis, phase)
            })
            .filter(|row| !row.paulis.is_identity())
            .collect()
    }
}

/// Pull a raw-table component back to its original native half-edge coordinate.
fn original_readout_bit(
    zx: &ZXGraph,
    columns: &BTreeMap<SurfaceColumn, usize>,
    column: usize,
    mut axis: Pauli,
) -> Option<usize> {
    let key = if let Some(node) = zx.nodes().get(column) {
        if let Some((neighbor, _)) = zx.neighbor_edges(node.id).next() {
            if matches!(node.kind, NodeKind::X | NodeKind::Z) && node.kind.cross_pauli() == axis {
                return None;
            }
            SurfaceColumn::Edge(node.pos.to_array(), zx.nodes()[neighbor].pos.to_array())
        } else {
            SurfaceColumn::Node(node.pos.to_array())
        }
    } else {
        let edge = zx.edge_by_id(column);
        axis = edge.source_pauli(axis);
        SurfaceColumn::of_zx_edge(zx, edge)
    };
    Some(2 * columns[&key] + usize::from(axis == Pauli::Z))
}

/// A combination of `rows` that reads record `name`, preferring one that
/// conflicts with no other record. Each condition is linear in the arm
/// components, so the admissible rows are a kernel searched for a reader.
fn readable_representative(
    zx: &ZXGraph,
    rows: &[crate::PauliString],
    name: &str,
    map_component: impl Fn(usize, Pauli) -> Option<(usize, Pauli)>,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<crate::zx::CoeffVec, BlockGraphError> {
    Ok(readable_choices(zx, rows, name, map_component, diagram, false)?.remove(0))
}

fn readable_choices(
    zx: &ZXGraph,
    rows: &[crate::PauliString],
    name: &str,
    map_component: impl Fn(usize, Pauli) -> Option<(usize, Pauli)>,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    all: bool,
) -> Result<Vec<crate::zx::CoeffVec>, BlockGraphError> {
    let unavailable = || StabilizerError::MeasurementSurfaceUnavailable {
        mvar: name.to_owned(),
    };
    let mut exact = Vec::new();
    let mut others = Vec::new();
    let mut readable = Vec::new();
    for node in zx.action_graph().ordered_nodes() {
        crate::CancellationToken::checkpoint()?;
        diagram.charge(1)?;
        let Action::Measure {
            name: record,
            target,
        } = &node.action
        else {
            continue;
        };
        let column = zx.measurement_column(target).ok_or_else(unavailable)?;
        let basis = match node.measurement.ok_or_else(unavailable)? {
            MeasurementObservable::Concrete(PauliBasis::X) => Pauli::X,
            MeasurementObservable::Concrete(PauliBasis::Z) => Pauli::Z,
            MeasurementObservable::Concrete(PauliBasis::Y)
            | MeasurementObservable::Selective(_) => Pauli::Y,
        };
        diagram.charge(
            zx.nodes()
                .get(column)
                .map_or(1, |node| zx.neighbor_ids(node.id).len().max(1))
                .saturating_mul(4),
        )?;
        let components = basis
            .iter_xz()
            .flat_map(|axis| zx.readout_components(column, axis))
            .map(|(column, axis)| map_component(column, axis))
            .collect::<Vec<_>>();
        if record != name {
            others.extend(components);
            continue;
        }
        readable = components;
        // A node record reads exactly its measured axis.
        if basis != Pauli::Y && matches!(target, MeasureTarget::Node(_)) {
            exact.extend(
                zx.readout_components(column, basis.flip())
                    .into_iter()
                    .map(|(column, axis)| map_component(column, axis)),
            );
        }
    }
    diagram.charge(exact.len().saturating_add(others.len()))?;
    let isolated = exact.iter().chain(&others).copied().collect::<Vec<_>>();
    let present = |row: &crate::PauliString, component: &Option<(usize, Pauli)>| {
        component.is_some_and(|(column, axis)| row.get(column) & axis)
    };
    for constraints in [isolated, exact].into_iter().skip(usize::from(all)) {
        crate::CancellationToken::checkpoint()?;
        let row_words = rows
            .first()
            .map_or(0, |row| row.x_words().len() + row.z_words().len());
        let coefficient_words = rows.len().div_ceil(64);
        let words = row_words.saturating_add(coefficient_words);
        // Bound scans, scratch allocation and XORs before the infallible kernel.
        diagram.charge(
            rows.len().saturating_mul(
                words
                    .saturating_add(constraints.len().saturating_mul(2))
                    .saturating_add(constraints.len().min(rows.len()).saturating_mul(words))
                    .saturating_add(readable.len()),
            ),
        )?;
        let mut kernel = rows.to_vec();
        let mut combinations = (0..rows.len())
            .map(|index| crate::zx::CoeffVec::singleton(index, rows.len()))
            .collect::<Vec<_>>();
        let pivots = crate::zx::gaussian_elimination_with_tracking(
            &mut kernel,
            &mut combinations,
            constraints,
            present,
            None,
        );
        crate::CancellationToken::checkpoint()?;
        if let Some((_, combination)) = kernel[pivots..]
            .iter()
            .zip(&combinations[pivots..])
            .find(|(row, _)| readable.iter().any(|component| present(row, component)))
        {
            diagram.charge(coefficient_words)?;
            if !all {
                return Ok(vec![combination.clone()]);
            }
            // A readable vector plus any unreadable kernel vector remains
            // readable. This gives a spanning set without enumerating XORs.
            let base = combination.clone();
            for (row, value) in kernel[pivots..].iter().zip(&mut combinations[pivots..]) {
                diagram.charge(coefficient_words + readable.len())?;
                if !readable.iter().any(|component| present(row, component)) {
                    value.xor_assign(&base);
                }
            }
            return Ok(combinations.split_off(pivots));
        }
    }
    Err(unavailable().into())
}

/// Transpose of the original-bit -> reduced-coordinate map for one concrete
/// graph. Each physical column is a distinct node or *directed* half-edge.
/// Consequently an original axis has exactly one writer. A reverse Hadamard
/// frame swaps its two destination bits. Named readouts have no destination.
pub(super) struct SurfaceProjection {
    offsets: Vec<usize>,
    bits: Vec<usize>,
}

impl SurfaceProjection {
    pub(super) fn new(plan: &GuardedReadoutPlan, zx: &ZXGraph) -> Self {
        let width = 2 * plan.columns.len();
        let mut offsets = vec![0; width + 1];
        for original in 0..width {
            if let Some(bit) = plan.coordinates.bit(original) {
                offsets[bit] += 1;
            }
        }
        // Turn counts into exclusive ends, then fill backwards to leave starts.
        for i in 1..offsets.len() {
            offsets[i] += offsets[i - 1];
        }
        let mut bits = vec![usize::MAX; offsets[width]];
        for (index, column) in plan.columns.iter().enumerate() {
            let destination = column.zx_column(zx);
            for axis in 0..2 {
                if let Some(bit) = plan.coordinates.bit(2 * index + axis) {
                    offsets[bit] -= 1;
                    // An unselected branch may have no such column. As in
                    // materialize_row, require it only for a nonzero value.
                    if let Some((id, flip)) = destination {
                        bits[offsets[bit]] = 2 * id + (axis ^ usize::from(flip));
                    }
                }
            }
        }
        Self { offsets, bits }
    }

    pub(super) fn expand(
        &self,
        row: &BooleanRow,
        zx: &ZXGraph,
        evaluate: impl Fn(DecisionId) -> bool,
    ) -> crate::PauliString {
        let mut paulis = crate::PauliString::new(zx.total_ids());
        for &(bit, guard) in row.terms() {
            if bit >= self.offsets.len() - 1 || !evaluate(guard) {
                continue;
            }
            for &target in &self.bits[self.offsets[bit]..self.offsets[bit + 1]] {
                assert_ne!(target, usize::MAX, "active surface column missing");
                let id = target / 2;
                let axis = [Pauli::X, Pauli::Z][target % 2];
                paulis.set(id, paulis.get(id) | axis);
            }
        }
        zx.reconstruct_raw_centers(&mut paulis);
        paulis
    }
}

pub(super) fn materialize_row(
    columns: impl IntoIterator<Item = (SurfaceColumn, usize)>,
    coordinates: &SurfaceCoordinates,
    row: &BooleanRow,
    zx: &ZXGraph,
    evaluate: impl Fn(DecisionId) -> bool,
) -> crate::PauliString {
    let mut paulis = crate::PauliString::new(zx.total_ids());
    for (column, index) in columns {
        let value = Pauli::from_xz(
            evaluate(coordinates.get(row, 2 * index)),
            evaluate(coordinates.get(row, 2 * index + 1)),
        );
        if value == Pauli::I {
            continue;
        }
        let (id, flip) = column
            .zx_column(zx)
            .expect("active surface column belongs to the supplied ZX graph");
        paulis.set(id, if flip { value.flip() } else { value });
    }
    zx.reconstruct_raw_centers(&mut paulis);
    paulis
}

/// Decision roots the causal readout planner keeps live across collections.
fn planner_roots<'a>(
    basis: &'a mut [BooleanRow],
    causal_basis: &'a mut [BooleanRow],
    available_rows: &'a mut BooleanRowSpace,
    readout_pivots: &'a mut GuardedPivots,
    availability: &'a mut Option<GuardedAvailability>,
) -> impl Iterator<Item = &'a mut DecisionId> {
    basis
        .iter_mut()
        .chain(causal_basis)
        .flat_map(BooleanRow::decisions_mut)
        .chain(available_rows.decisions_mut())
        .chain(readout_pivots.rows.decisions_mut())
        .chain(
            availability
                .iter_mut()
                .flat_map(|state| state.pivots.rows.decisions_mut()),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn surface_space(
        source: &crate::BlockGraph,
        limits: ModuleCertificationLimits,
    ) -> GuardedSurfaceSpace {
        GuardedSurfaceSpace::new(
            GuardedTopology::new(source, limits).unwrap(),
            &HashMap::new(),
            limits,
        )
        .unwrap()
    }

    fn deferred_graph(source: &str) -> crate::BlockGraph {
        crate::lower_blog_ast_deferred(&crate::parse_blog_to_ast(source).unwrap(), []).unwrap()
    }

    #[test]
    fn spatial_hadamard_readout_uses_one_frame_for_both_pipe_and_action_directions() {
        for pipe in ["1 -H> +X", "4 -H> -X"] {
            for target in ["[0,0,1] -> +X", "[1,0,1] -> -X"] {
                for (caps, expected) in [
                    (["Z", "X"], Some(Pauli::Z)),
                    (["X", "Z"], None),
                    (["Y", "Y"], Some(Pauli::Y)),
                ] {
                    let source = format!(
                        "BLOG 1.0\n1: XZX [0,0,1]\n4: ZXZ [1,0,1]\n{pipe}\n\
                         5: {} [0,0,2]\n1 -> 5\n6: {} [1,0,2]\n4 -> 6\nm = measure {target}\n",
                        caps[0], caps[1]
                    );
                    let graph = deferred_graph(&source);
                    let Some(expected) = expected else {
                        let err = graph.validate().unwrap_err();
                        assert!(
                            matches!(err, BlockGraphError::Stabilizer(
                            StabilizerError::UnavailableControlParity { ref mvar, .. }
                        ) if mvar == "m"),
                            "{err:?} {source}"
                        );
                        continue;
                    };
                    graph.validate().unwrap();
                    for rows in [
                        graph.stabilizers().unwrap(),
                        graph
                            .planned_surfaces(&[], ModuleCertificationLimits::DEFAULT)
                            .unwrap(),
                    ] {
                        let read = rows
                            .iter()
                            .find(|row| row.measurement_name() == Some("m"))
                            .unwrap();
                        let edge = (IVec3::Z, IVec3::new(1, 0, 1));
                        assert_eq!(read.stabilizer.interior_edges[&edge], expected, "{source}");
                    }
                }
            }
        }
    }

    #[test]
    fn crossing_readout_must_retain_support_after_output_closure() {
        let source = "BLOG 1.0
0: XXZ [1,0,0]
1: XXZ [0,0,0]
2: XXZ [-1,0,0]
3: XXZ [0,1,0]
4: Port [1,1,0] role=output
5: ZXZ [-2,0,0]
6: ZXZ [-1,1,0]
0 -> 1
1 -> 2
1 -> 3
0 -> 4
2 -> 5
3 -> 6
m = measure 0";
        let graph = deferred_graph(source);
        for error in [
            graph.validate().unwrap_err(),
            graph.stabilizers().unwrap_err(),
            graph
                .planned_surfaces(&[], ModuleCertificationLimits::DEFAULT)
                .unwrap_err(),
        ] {
            assert!(
                matches!(error, BlockGraphError::Stabilizer(
                StabilizerError::MeasurementSurfaceUnavailable { ref mvar }
            ) if mvar == "m"),
                "{error:?}"
            );
        }
        // The fork still has a closed path through the other interior cube.
        let graph = source
            .replace("measure 0", "measure 2")
            .parse::<crate::BlockGraph>()
            .unwrap();
        let rows = graph.stabilizers().unwrap();
        let read = rows
            .iter()
            .find(|row| row.measurement_name() == Some("m"))
            .unwrap();
        assert_eq!(read.stabilizer.interior_nodes[&IVec3::NEG_X], Pauli::Z);
    }

    #[test]
    fn crossing_readers_can_exchange_colliding_representatives() {
        let graph = deferred_graph(
            "BLOG 1.0
0: XXZ [0,0,0]
1: ZXZ [1,0,0]
2: ZXZ [-1,0,0]
3: XZZ [0,1,0]
4: XZZ [0,-1,0]
0 -> 1
0 -> 2
0 -> 3
0 -> 4
m0 = measure 0
m1 = measure 1
m2 = measure 2",
        );
        graph.validate().unwrap();
        let rows = graph.stabilizers().unwrap();
        assert_eq!(
            rows.iter()
                .filter(|row| row.measurement_name().is_some())
                .count(),
            3
        );
        let mut space = surface_space(&graph, ModuleCertificationLimits::DEFAULT);
        let zx = space.take_representative_zx().unwrap();
        assert!(matches!(
            space.check_crossing_readout(&zx, &BooleanRow::default(), "m0", IVec3::ZERO, Pauli::Z),
            Err(BlockGraphError::Stabilizer(
                StabilizerError::MeasurementSurfaceUnavailable { .. }
            ))
        ));
    }

    #[test]
    fn temporal_wire_readouts_are_not_diagnosed_as_crossings() {
        for end in ["ZXZ", "Port"] {
            let graph = deferred_graph(&format!(
                "BLOG 1.0
0: ZXZ [0,0,0]
1: ZXZ [0,0,1]
2: ZXZ [0,0,2]
3: {end} [0,0,3]{}
0 -> 1
1 -> 2
2 -> 3
m = measure 1
n = measure 2",
                if end == "Port" { " role=output" } else { "" }
            ));
            let error = graph.validate().unwrap_err();
            assert!(
                !matches!(
                    error,
                    BlockGraphError::Stabilizer(StabilizerError::DependentCrossingReadouts { .. })
                ),
                "{error:?}"
            );
        }
    }

    #[test]
    fn dependent_crossing_readouts_report_the_xor_relation() {
        let source = "BLOG 1.0
0: XXZ [0,0,0]
1: XXZ [1,0,0]
2: ZXZ [2,0,0]
3: ZXZ [-1,0,0]
0 -> 1
1 -> 2
0 -> 3
m = measure 0";
        let bent = source
            .replace("ZXZ [2,0,0]", "XZZ [1,1,0]")
            .replace("ZXZ [-1,0,0]", "XZZ [0,1,0]");
        for source in [source, &bent] {
            deferred_graph(source).validate().unwrap();
            let graph = deferred_graph(&format!("{source}\nn = measure 1"));
            let error = graph
                .planned_surfaces(&[], ModuleCertificationLimits::DEFAULT)
                .unwrap_err();
            assert!(
                matches!(error, BlockGraphError::Stabilizer(
                StabilizerError::DependentCrossingReadouts { ref labels }
            ) if labels == &["m", "n"]),
                "{error:?}"
            );
            assert!(error.to_string().contains("m ^ n = 0"));
        }
    }

    fn import_decisions(
        source: &bloq_utils::boolean::BooleanDecisionDiagram,
        target: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) -> Vec<DecisionId> {
        let mut roots = vec![ZERO, ONE];
        for node in source.nodes() {
            let imported = target
                .make_node(node.variable, roots[node.low.0], roots[node.high.0])
                .unwrap();
            roots.extend([imported, !imported]);
        }
        roots
    }

    fn remap_surface(mut surface: GuardedSurface, roots: &[DecisionId]) -> GuardedSurface {
        // Keep this independent of the root iterator used by production collection.
        surface.row = BooleanRow::from_terms(
            roots[surface.row.active.0],
            surface
                .row
                .terms()
                .iter()
                .map(|&(column, root)| (column, roots[root.0])),
        );
        for (_, root) in &mut surface.feedbacks {
            *root = roots[root.0];
        }
        match &mut surface.kind {
            GuardedSurfaceKind::Readout { folds, .. } => {
                for (_, root) in folds {
                    *root = roots[root.0];
                }
            }
            GuardedSurfaceKind::OutputFrame { folds, .. } => {
                for (_, _, root) in folds {
                    *root = roots[root.0];
                }
            }
            GuardedSurfaceKind::LogicalReadout => {}
        }
        surface
    }

    #[track_caller]
    fn assert_same_surface(actual: &GuardedSurface, expected: &GuardedSurface) {
        assert_eq!(actual.row.active, expected.row.active);
        assert_eq!(
            actual.row.terms(),
            expected.row.terms(),
            "complete raw witness: {:?}",
            actual.kind
        );
        assert_eq!(actual.feedbacks, expected.feedbacks);
        assert_eq!(actual.kind, expected.kind, "ordered role, label, and folds");
    }

    #[test]
    fn packed_crossing_readers_match_exact_dense_choices_and_original_queries() {
        let isolated = crate::BlockGraph::from_text(
            "BLOG 1.0\nmodule main {\n0: XZX [0,0,0]\n1: ZXZ [2,0,0]\n}",
        )
        .unwrap()
        .flatten()
        .unwrap();
        let cases = [
            (
                crate::GalleryItem::CZSpatialH
                    .build()
                    .materialize_root_graph()
                    .unwrap(),
                IVec3::new(1, 0, 1),
                IVec3::new(0, 0, 1),
            ),
            (
                crate::GalleryItem::S
                    .build()
                    .materialize_root_graph()
                    .unwrap(),
                IVec3::new(1, 0, 2),
                IVec3::new(0, 0, 1),
            ),
            (isolated, IVec3::ZERO, IVec3::new(2, 0, 0)),
        ];
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut saw_reverse_h = false;
        let mut saw_y = false;
        for (case, (mut source, read, other)) in cases.into_iter().enumerate() {
            source
                .set_actions_lenient(vec![
                    Action::Measure {
                        name: "read".into(),
                        target: MeasureTarget::Node(read),
                    },
                    Action::Measure {
                        name: "other".into(),
                        target: MeasureTarget::Node(other),
                    },
                ])
                .unwrap();
            let source = source.fix_shadowed_faces();
            let zx = ZXGraph::from_block_graph_for_analysis(&source).unwrap();
            saw_reverse_h |= zx
                .edges()
                .iter()
                .any(|edge| edge.hadamard && edge.n1 > edge.n2);
            saw_y |= zx.nodes().iter().any(|node| node.kind == NodeKind::Y);
            let mut space = surface_space(&source, limits);
            for order in 0..3 {
                let mut rows = space.rows.clone();
                if case == 2 {
                    let read = rows
                        .iter()
                        .find(|row| {
                            space.coordinates.get(
                                row,
                                2 * space.columns[&SurfaceColumn::Node(read.to_array())],
                            ) == ONE
                        })
                        .unwrap()
                        .clone();
                    let other = rows
                        .iter()
                        .find(|row| {
                            space.coordinates.get(
                                row,
                                2 * space.columns[&SurfaceColumn::Node(other.to_array())] + 1,
                            ) == ONE
                        })
                        .unwrap()
                        .clone();
                    // The last row pivots into the prefix; its old first row
                    // moves behind the duplicate reader in the surviving suffix.
                    rows = vec![read.clone(), read, other];
                }
                if order == 1 {
                    rows.reverse();
                }
                if order == 2 && rows.len() >= 2 {
                    let mut dependent = rows[0].clone();
                    dependent
                        .xor_scaled(&rows[1], ONE, &mut space.topology.diagram)
                        .unwrap();
                    rows.insert(0, dependent);
                }
                let ordinals = rows
                    .iter()
                    .flat_map(|row| row.terms().iter().map(|&(column, _)| column))
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .enumerate()
                    .map(|(ordinal, column)| (column, ordinal))
                    .collect::<BTreeMap<_, _>>();
                let packed = rows
                    .iter()
                    .map(|row| {
                        crate::PauliString::from_terms(
                            ordinals.len(),
                            row.terms()
                                .iter()
                                .map(|&(column, _)| (ordinals[&column], Pauli::X)),
                        )
                    })
                    .collect::<Vec<_>>();
                let raw = rows
                    .iter()
                    .map(|row| space.materialize_row(row, &zx, |bit| bit == ONE))
                    .collect::<Vec<_>>();
                let mapped = |column, axis| {
                    let original = original_readout_bit(&zx, &space.columns, column, axis)?;
                    let compact = space.coordinates.bit(original)?;
                    ordinals.get(&compact).map(|&column| (column, Pauli::X))
                };
                for (raw, packed) in raw.iter().zip(&packed) {
                    for column in 0..zx.total_ids() {
                        for axis in [Pauli::X, Pauli::Z] {
                            assert_eq!(
                                raw.get(column) & axis,
                                mapped(column, axis)
                                    .is_some_and(|(column, axis)| packed.get(column) & axis)
                            );
                        }
                    }
                }
                for name in ["read", "other"] {
                    let expected = readable_representative(
                        &zx,
                        &raw,
                        name,
                        |column, axis| Some((column, axis)),
                        &mut Default::default(),
                    );
                    let actual = readable_representative(
                        &zx,
                        &packed,
                        name,
                        mapped,
                        &mut Default::default(),
                    );
                    let signature = |result: Result<crate::zx::CoeffVec, BlockGraphError>| {
                        result
                            .map(|coefficients| coefficients.to_indices())
                            .map_err(|error| format!("{error:?}"))
                    };
                    assert_eq!(
                        signature(actual),
                        signature(expected),
                        "case {case}, order {order}, {name}"
                    );
                    if case == 2 && order == 0 && name == "read" {
                        assert_eq!(
                            readable_representative(
                                &zx,
                                &packed,
                                name,
                                mapped,
                                &mut Default::default()
                            )
                            .unwrap()
                            .to_indices(),
                            [1]
                        );
                    }
                }
            }
        }
        assert!(saw_reverse_h && saw_y);
    }

    #[test]
    fn terminal_witness_churn_compacts_without_decision_pressure() {
        let mut space = surface_space(
            &crate::BlockGraph::new(),
            ModuleCertificationLimits::DEFAULT,
        );
        space.topology.diagram.start_witness_tape([], 4).unwrap();
        let mut live = BooleanRow::from_terms(ONE, [(0, ONE)]);
        live.defer_coefficients(&mut space.topology.diagram)
            .unwrap();
        for column in 1..16 {
            let mut dead = BooleanRow::from_terms(ONE, [(column, ONE)]);
            dead.defer_coefficients(&mut space.topology.diagram)
                .unwrap();
            drop(dead);
            space
                .check_terminal_roots([], [std::slice::from_mut(&mut live)], std::iter::empty())
                .unwrap();
        }
        assert_eq!(
            live.probe_coefficients(&[0, 1], &mut space.topology.diagram)
                .unwrap(),
            [ONE, ZERO]
        );
    }

    #[test]
    fn gc_policy_graph_remaps_pending_roots_and_keeps_explicit_quota_checks() {
        for limit in [2 * READOUT_COLLECTION_TARGET, usize::MAX] {
            let limits = ModuleCertificationLimits {
                max_witness_nodes: limit,
                ..ModuleCertificationLimits::DEFAULT
            };
            let mut space = surface_space(&crate::BlockGraph::new(), limits);
            space.topology.diagram.make_node(9, ZERO, ONE).unwrap();
            let live = space.topology.diagram.make_node(0, ZERO, ONE).unwrap();
            let mut pending = BooleanRow::from_terms(live, [(0, live)]);
            space.next_readout_collection = 0;
            space.check_readout_budget([&mut pending]).unwrap();
            assert_eq!(space.topology.diagram.nodes().len(), 1);
            assert_ne!(pending.active, live, "the dead predecessor is removed");
            assert_eq!(pending.get(0), pending.active);
            for value in [false, true] {
                assert_eq!(
                    space.topology.diagram.evaluate(pending.active, |_| value),
                    value
                );
            }
            let spent = space.topology.diagram.steps();
            space.check_readout_budget([&mut pending]).unwrap();
            assert_eq!(
                space.topology.diagram.steps(),
                spent,
                "unchanged live data does not recollect"
            );

            space.limits.max_witness_nodes = 0;
            assert!(matches!(
                space.check_readout_budget([&mut pending]),
                Err(BlockGraphError::Stabilizer(
                    StabilizerError::ResourceLimited {
                        phase: "guarded readout coefficients",
                        observed: 1,
                        limit: 0,
                    }
                ))
            ));
        }
    }

    #[track_caller]
    pub(super) fn assert_same_raw_plan(
        actual: &GuardedSurfaceSpace,
        expected: &GuardedSurfaceSpace,
    ) {
        // Both plans use the same source variable order; compare raw functions
        // on every assignment, including outside activation and source domain.
        let mut canonical = expected.topology.diagram.clone();
        let remap = import_decisions(&actual.topology.diagram, &mut canonical);
        assert_eq!(actual.columns, expected.columns);
        assert_eq!(remap[actual.topology.domain.0], expected.topology.domain);
        assert_eq!(actual.surfaces.len(), expected.surfaces.len());
        for (actual_surface, expected_surface) in actual.surfaces.iter().zip(&expected.surfaces) {
            let mut actual_surface = actual_surface.clone();
            actual_surface.row = actual.coordinates.expand(&actual_surface.row);
            let actual_surface = remap_surface(actual_surface, &remap);
            let mut expected_surface = expected_surface.clone();
            expected_surface.row = expected.coordinates.expand(&expected_surface.row);
            assert_same_surface(&actual_surface, &expected_surface);
        }
    }

    #[test]
    fn packed_source_normalization_matches_sparse_original_queries() {
        let row = |bits: &[usize]| BooleanRow::from_terms(ONE, bits.iter().map(|&bit| (bit, ONE)));
        let source_rows = vec![row(&[0]), row(&[2]), row(&[4]), row(&[6]), row(&[0, 2])];
        let queries = crate::FxHashMap::from_iter([
            (vec![0], vec![(0, ONE)]),
            (vec![2], vec![(0, ONE), (2, ONE)]),
            (vec![4], vec![(2, ONE), (4, ONE)]),
            (vec![6], vec![(4, ONE), (6, ONE)]),
            (vec![0, 2], vec![(4, ONE), (6, ONE)]),
        ]);
        let width = 8;
        let mut compared = 0;
        for bits in 0..4096usize {
            let vectors = [bits & 15, (bits >> 4) & 15, (bits >> 8) & 15];
            if (1..8).any(|selection| {
                vectors.iter().enumerate().fold(0, |sum, (index, &row)| {
                    sum ^ if selection & (1 << index) != 0 {
                        row
                    } else {
                        0
                    }
                }) == 0
            }) {
                continue;
            }
            compared += 1;
            let rows = (0..3)
                .map(|index| {
                    BooleanRow::from_terms(
                        ONE,
                        (0..4).filter_map(|column| {
                            (bits & (1 << (4 * index + column)) != 0).then_some((2 * column, ONE))
                        }),
                    )
                })
                .collect::<Vec<_>>();
            let expected = GuardedSurfaceSpace::restore_source_basis_sparse(
                rows.clone(),
                &source_rows,
                &queries,
                &mut Default::default(),
            )
            .unwrap();
            let actual = GuardedSurfaceSpace::restore_source_basis_packed(
                rows,
                &source_rows,
                &queries,
                width,
                usize::MAX,
                &mut Default::default(),
            )
            .unwrap();
            assert_eq!(
                actual
                    .into_iter()
                    .map(BooleanRow::into_terms)
                    .collect::<Vec<_>>(),
                expected
                    .into_iter()
                    .map(BooleanRow::into_terms)
                    .collect::<Vec<_>>()
            );
        }
        assert_eq!(compared, 2520);
        let mut limited = bloq_utils::boolean::BooleanDecisionDiagram::with_limits(
            bloq_utils::boolean::BooleanLimits {
                max_nodes: 0,
                max_steps: 0,
            },
        );
        assert!(matches!(
            GuardedSurfaceSpace::restore_source_basis_packed(
                vec![row(&[0])],
                &source_rows,
                &queries,
                width,
                usize::MAX,
                &mut limited
            ),
            Err(BlockGraphError::Stabilizer(
                StabilizerError::ResourceLimited {
                    phase: "Boolean work steps",
                    ..
                }
            ))
        ));
        let token = crate::CancellationToken::new();
        token.scope(|| {
            token.cancel();
            assert!(matches!(
                GuardedSurfaceSpace::restore_source_basis_packed(
                    vec![row(&[0])],
                    &source_rows,
                    &queries,
                    width,
                    usize::MAX,
                    &mut Default::default()
                ),
                Err(BlockGraphError::Stabilizer(StabilizerError::Cancelled(_)))
            ));
        });
    }

    #[test]
    fn equality_reduction_preserves_original_readout_and_frame_queries() {
        for gallery in [
            crate::GalleryItem::CNOT,
            crate::GalleryItem::CZSpatialH,
            crate::GalleryItem::CZTemporalH,
            crate::GalleryItem::S,
            crate::GalleryItem::T,
            crate::GalleryItem::TWithPreparedY,
            crate::GalleryItem::THTH,
            crate::GalleryItem::XMemory,
            crate::GalleryItem::YMemory,
            crate::GalleryItem::Stability,
            crate::GalleryItem::GHZSlideThenGlide,
        ] {
            let source = gallery
                .build()
                .materialize_root_graph()
                .unwrap()
                .fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let topology = GuardedTopology::new(&source, limits).unwrap();
            let mut actual = GuardedSurfaceSpace::build::<true>(
                topology.clone(),
                &HashMap::new(),
                limits,
                &HashMap::new(),
            )
            .unwrap();
            let mut expected = GuardedSurfaceSpace::build::<false>(
                topology,
                &HashMap::new(),
                limits,
                &HashMap::new(),
            )
            .unwrap();
            assert!(!actual.coordinates.aliases.is_empty(), "{gallery:?}");
            assert_eq!(
                actual
                    .rows
                    .iter()
                    .map(|row| actual.coordinates.expand(row).into_terms())
                    .collect::<Vec<_>>(),
                expected
                    .rows
                    .iter()
                    .map(|row| row.clone().into_terms())
                    .collect::<Vec<_>>(),
                "ordered original tensor-source basis for {gallery:?}"
            );
            let zx = ZXGraph::from_block_graph_for_analysis(&source).unwrap();
            assert_eq!(
                actual
                    .relation_view()
                    .materialize_relation(&zx, |value| value == ONE),
                expected.materialize_relation(&zx, |value| value == ONE),
                "certificate presentation keeps original support for {gallery:?}"
            );
            for space in [&mut actual, &mut expected] {
                space.native_gauges = space.certify_native_gauges().unwrap();
                space.plan_causal_readouts::<true, true>().unwrap();
                space.lift_native_surfaces().unwrap();
                // Compare the complete physical recipes after the compiler's
                // prescribed back-substitution, keeping production rows triangular.
                expand_output_folds(&mut space.surfaces, &mut space.topology.diagram);
            }
            assert_same_raw_plan(&actual, &expected);
        }
    }

    #[test]
    fn symbolic_and_module_reduction_preserves_original_queries_and_plans() {
        let conditional = crate::lower_blog_graph_ast_deferred(
            &crate::parse_blog_program_to_ast(include_str!(
                "../../../docs/fixtures/conditional_cz_strip.blog"
            ))
            .unwrap(),
        )
        .unwrap();
        for program in [
            crate::GalleryItem::PhaseGradientK4.build(),
            crate::GalleryItem::ThreeBitAdder.build(),
            conditional,
        ] {
            let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
            let source = linked.graph.fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let topology = GuardedTopology::new(&source, limits).unwrap();
            let mut actual = GuardedSurfaceSpace::build::<true>(
                topology.clone(),
                &linked.sites,
                limits,
                &HashMap::new(),
            )
            .unwrap();
            let mut expected = GuardedSurfaceSpace::build::<false>(
                topology,
                &linked.sites,
                limits,
                &HashMap::new(),
            )
            .unwrap();
            assert!(
                actual
                    .rows
                    .iter()
                    .map(|row| row.terms().len())
                    .sum::<usize>()
                    < expected
                        .rows
                        .iter()
                        .map(|row| row.terms().len())
                        .sum::<usize>(),
                "fixture must exercise a smaller stored complete relation"
            );
            assert_eq!(
                actual
                    .rows
                    .iter()
                    .map(|row| (row.active, actual.coordinates.expand(row).into_terms()))
                    .collect::<Vec<_>>(),
                expected
                    .rows
                    .iter()
                    .map(|row| (row.active, row.clone().into_terms()))
                    .collect::<Vec<_>>()
            );
            for space in [&mut actual, &mut expected] {
                space.plan_causal_readouts::<true, true>().unwrap();
                expand_output_folds(&mut space.surfaces, &mut space.topology.diagram);
            }
            assert_same_raw_plan(&actual, &expected);
        }
    }

    #[test]
    fn correlation_columns_are_edges_except_for_isolated_variants() {
        for gallery in [
            crate::GalleryItem::XMemory,
            crate::GalleryItem::YMemory,
            crate::GalleryItem::CNOT,
            crate::GalleryItem::T,
            crate::GalleryItem::ThreeBitAdder,
        ] {
            let graph = gallery
                .build()
                .materialize_root_graph()
                .unwrap()
                .fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let space = surface_space(&graph, limits);
            let isolated = space
                .local
                .iter()
                .filter(|(_, variants)| {
                    variants
                        .iter()
                        .any(|variant| variant.zx.neighbor_edges(variant.node).next().is_none())
                })
                .map(|(&position, _)| position)
                .collect::<BTreeSet<_>>();
            let centers = space
                .columns
                .keys()
                .filter_map(|column| match column {
                    SurfaceColumn::Node(position) => Some(*position),
                    SurfaceColumn::Edge(_, _) => None,
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(centers, isolated, "{gallery:?}");
            let plan = space.plan_readouts().unwrap();
            for (position, variants) in &plan.local {
                for variant in variants {
                    assert_eq!(variant.center.is_some(), variant.arms.is_empty());
                    assert!(variant.center.is_none() || isolated.contains(position));
                }
            }
        }
    }

    #[test]
    fn a_conditionally_isolated_site_keeps_its_memory_direction() {
        // Exercise local guarded algebra directly. Authored branch interfaces
        // independently reject disconnected blocks inside an arm.
        let isolated = crate::GalleryItem::XMemory
            .build()
            .materialize_root_graph()
            .unwrap();
        let mut connected = isolated.clone();
        connected.add_block(crate::Block::new(
            IVec3::Z,
            crate::BlockKind::Cube(crate::CubeKind::ZXX),
        ));
        connected.add_pipe(crate::Pipe::new(IVec3::ZERO, crate::Direction::ZPLUS));
        let connected = Arc::new(connected.fix_shadowed_faces());
        let isolated = Arc::new(isolated.fix_shadowed_faces());
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut topology = GuardedTopology::new(&connected, limits).unwrap();
        topology
            .variables
            .push(crate::GuardedVariable::Outcome("enable".to_owned()));
        let enabled = topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let disabled = topology.diagram.negate(enabled).unwrap();
        topology.sites.insert(
            [0; 3],
            vec![
                crate::GuardedProjection {
                    guard: disabled,
                    graph: Arc::clone(&isolated),
                },
                crate::GuardedProjection {
                    guard: enabled,
                    graph: Arc::clone(&connected),
                },
            ],
        );
        topology.sites.get_mut(&IVec3::Z.to_array()).unwrap()[0].guard = enabled;
        let space = GuardedSurfaceSpace::new(topology, &HashMap::new(), limits).unwrap();
        assert!(space.columns.contains_key(&SurfaceColumn::Node([0; 3])));
        for enabled in [false, true] {
            let graph = if enabled { &connected } else { &isolated };
            let zx = ZXGraph::from_block_graph_for_analysis(graph).unwrap();
            let actual = super::super::modular::canonical_external_basis(
                space.evaluate(&zx, &HashMap::from([("enable".to_owned(), enabled)])),
                zx.total_ids(),
            );
            assert_eq!(actual, zx.to_signed_external_generator_table());
        }
    }

    #[test]
    fn sparse_readout_projection_visits_pivots_introduced_by_substitution() {
        let mut diagram = bloq_utils::boolean::BooleanDecisionDiagram::with_limits(
            bloq_utils::boolean::BooleanLimits::UNLIMITED,
        );
        let guard = diagram.make_node(0, ZERO, ONE).unwrap();
        let mut pivots = GuardedPivots::default();
        pivots
            .insert_residual::<false>(
                BooleanRow::from_terms(ONE, [(5, ONE), (10, guard), (70, ONE)]),
                [5].into_iter(),
                &mut diagram,
            )
            .unwrap();
        pivots
            .insert_residual::<false>(
                BooleanRow::from_terms(ONE, [(10, ONE), (90, ONE)]),
                [10].into_iter(),
                &mut diagram,
            )
            .unwrap();
        let mut row = BooleanRow::from_terms(ONE, [(5, ONE)]);
        pivots.project(&mut row, &mut diagram).unwrap();
        assert_eq!(row.terms(), &[(70, ONE), (90, guard)]);
    }

    thread_local! {
        pub(super) static KEEP_OUTPUT_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn shorter_adder_equations_expand_to_the_same_rows_and_feedbacks() {
        check_adder_shortening::<true>();
        check_adder_shortening::<false>();
    }

    fn check_adder_shortening<const FACTORED: bool>() {
        let source = bloq_test::benchmark::controlled_adder(8);
        let program = crate::parse_inline_graph(&source.to_blog_text()).unwrap();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let graph = linked.graph.fix_shadowed_faces();
        let limits = ModuleCertificationLimits::DEFAULT;
        let make = || {
            let mut space = GuardedSurfaceSpace::new(
                GuardedTopology::new(&graph, limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap();
            space
                .plan_causal_readouts_with_fast_path::<true, true, FACTORED>(usize::MAX)
                .unwrap();
            space
        };
        KEEP_OUTPUT_ROWS.set(true);
        let mut original = make();
        KEEP_OUTPUT_ROWS.set(false);
        let mut shortened = make();
        let size = |space: &GuardedSurfaceSpace| {
            space
                .surfaces
                .iter()
                .map(|s| s.row.terms().len())
                .sum::<usize>()
        };
        assert!(size(&shortened) < size(&original));
        for space in [&mut original, &mut shortened] {
            assert_output_folds_match_dense(space);
            expand_output_folds(&mut space.surfaces, &mut space.topology.diagram);
        }
        assert_same_raw_plan(&shortened, &original);
    }

    #[test]
    fn deferred_terminal_witnesses_preserve_raw_reference_rows_and_folds() {
        let mut prepared = crate::GalleryItem::OneDYoked
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection");
        prepared
            .set_block_kind(IVec3::ZERO, crate::BlockKind::T)
            .unwrap();
        let cases = [
            crate::GalleryItem::XMemory
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::T
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::TWithPreparedY
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::CCZGateTeleport
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::CZSpatialH
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::CZTemporalH
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            crate::GalleryItem::ThreeBitAdder
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection"),
            prepared.clone(),
            prepared.flip_xz_basis().unwrap(),
            crate::parse_inline_graph(&bloq_test::benchmark::yoked_memory(32).to_blog_text())
                .unwrap(),
        ];
        for graph in cases {
            let graph = graph.fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let build = || surface_space(&graph, limits);
            let mut expanded = build();
            expanded.plan_causal_readouts::<true, false>().unwrap();
            let mut taped = build();
            taped.plan_causal_readouts::<true, true>().unwrap();
            assert_same_raw_plan(&taped, &expanded);
            assert_output_folds_match_dense(&mut taped);
        }
    }

    fn assert_output_folds_match_dense(space: &mut GuardedSurfaceSpace) {
        let frames = space
            .surfaces
            .iter()
            .filter_map(|surface| {
                let GuardedSurfaceKind::OutputFrame { port, basis, folds } = &surface.kind else {
                    return None;
                };
                Some((
                    *port,
                    usize::from(*basis == PauliBasis::X),
                    surface.row.clone(),
                    folds.clone(),
                ))
            })
            .collect::<Vec<_>>();
        let outputs = frames
            .iter()
            .map(|(port, axis, row, _)| (*port, *axis, row.active != ZERO))
            .collect::<Vec<_>>();
        for (index, (_, _, row, actual)) in frames.iter().enumerate() {
            let mut expected = Vec::new();
            for &(port, axis, active) in &outputs[index + 1..] {
                if !active {
                    continue;
                }
                let terms = space.component_terms(
                    SurfaceColumn::Node(port.to_array()),
                    [Pauli::X, Pauli::Z][axis],
                );
                let diagram = &mut space.topology.diagram;
                diagram.charge(terms.len()).unwrap();
                let value = terms.iter().fold(ZERO, |value, &(column, weight)| {
                    let term = diagram
                        .apply(BooleanOp::And, weight, row.get(column))
                        .unwrap();
                    diagram.apply(BooleanOp::Xor, value, term).unwrap()
                });
                let guard = diagram.apply(BooleanOp::And, row.active, value).unwrap();
                if guard != ZERO {
                    expected.push((
                        port,
                        if axis == 0 {
                            PauliBasis::Z
                        } else {
                            PauliBasis::X
                        },
                        guard,
                    ));
                }
            }
            assert_eq!(*actual, expected, "output fold order and Boolean guards");
        }
    }

    #[test]
    fn independent_outputs_have_no_cross_folds() {
        let mut graph = crate::BlockGraph::new();
        for x in 0..32 {
            for (z, kind) in [
                (0, crate::BlockKind::Port),
                (1, crate::BlockKind::Cube(crate::CubeKind::ZXZ)),
                (2, crate::BlockKind::Port),
            ] {
                graph.add_block(crate::Block::new(IVec3::new(x, 0, z), kind));
            }
            for z in 0..2 {
                graph.add_pipe(crate::Pipe::new(
                    IVec3::new(x, 0, z),
                    crate::Direction::ZPLUS,
                ));
            }
        }
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&graph, limits);
        space.plan_causal_readouts::<true, true>().unwrap();
        assert_output_folds_match_dense(&mut space);
        let mut outputs = Vec::new();
        for surface in &space.surfaces {
            if let GuardedSurfaceKind::OutputFrame { port, basis, folds } = &surface.kind {
                assert!(
                    folds.is_empty(),
                    "independent wires have no cross-output fold"
                );
                outputs.push((
                    *port,
                    usize::from(*basis == PauliBasis::X),
                    surface.row.active != ZERO,
                ));
            }
        }
        assert_eq!(outputs.len(), 64);
    }

    #[test]
    fn output_folds_probe_only_the_smaller_support() {
        let limits = ModuleCertificationLimits {
            max_boolean_steps: 100,
            ..ModuleCertificationLimits::DEFAULT
        };
        let mut space = surface_space(&crate::BlockGraph::new(), limits);
        let row = BooleanRow::from_terms(ONE, (0..4096).map(|column| (column, ONE)));
        let outputs = [(IVec3::ZERO, 0, true), (IVec3::Z, 0, true)];
        let columns = BTreeMap::from([(0, vec![(1, ONE)])]);
        assert_eq!(
            space.output_folds(&row, 0, &outputs, &columns).unwrap(),
            [(IVec3::Z, PauliBasis::Z, ONE)]
        );
    }

    fn add_fold(
        surfaces: &mut [GuardedSurface],
        index: usize,
        target: usize,
        guard: DecisionId,
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) {
        let row = surfaces[target].row.clone();
        let feedbacks = surfaces[target].feedbacks.clone();
        surfaces[index]
            .row
            .xor_scaled(&row, guard, diagram)
            .unwrap();
        let mut combined = surfaces[index]
            .feedbacks
            .iter()
            .copied()
            .collect::<BTreeMap<_, _>>();
        for (ordinal, value) in feedbacks {
            let value = diagram.apply(BooleanOp::And, guard, value).unwrap();
            let previous = combined.entry(ordinal).or_insert(ZERO);
            *previous = diagram.apply(BooleanOp::Xor, *previous, value).unwrap();
        }
        surfaces[index].feedbacks = combined
            .into_iter()
            .filter(|(_, value)| *value != ZERO)
            .collect();
    }

    /// Compare every physical coefficient and source action sign after both
    /// kinds of triangular substitution, on all assignments simultaneously.
    #[track_caller]
    pub(super) fn assert_same_expanded_plan(
        actual: &mut GuardedSurfaceSpace,
        expected: &mut GuardedSurfaceSpace,
    ) {
        for space in [&mut *actual, &mut *expected] {
            let surfaces = &mut space.surfaces;
            let diagram = &mut space.topology.diagram;
            let mut earlier = HashMap::new();
            for index in 0..surfaces.len() {
                let GuardedSurfaceKind::Readout { name, folds } = &mut surfaces[index].kind else {
                    continue;
                };
                let name = name.clone();
                for (predecessor, guard) in std::mem::take(folds) {
                    let target = earlier[&predecessor];
                    add_fold(surfaces, index, target, guard, diagram);
                }
                earlier.insert(name, index);
            }
            expand_output_folds(surfaces, diagram);
            surfaces.sort_by_key(|surface| match &surface.kind {
                GuardedSurfaceKind::Readout { name, .. } => (0, name.clone(), [0; 3], false),
                GuardedSurfaceKind::OutputFrame { port, basis, .. } => {
                    (1, String::new(), port.to_array(), *basis == PauliBasis::X)
                }
                GuardedSurfaceKind::LogicalReadout => (2, String::new(), [0; 3], false),
            });
        }
        assert_same_raw_plan(actual, expected);
    }

    fn expand_output_folds(
        surfaces: &mut [GuardedSurface],
        diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
    ) {
        let mut later = HashMap::<_, usize>::new();
        for index in (0..surfaces.len()).rev() {
            let GuardedSurfaceKind::OutputFrame { port, basis, folds } = &mut surfaces[index].kind
            else {
                continue;
            };
            let key = (*port, *basis);
            for (port, basis, guard) in std::mem::take(folds) {
                let &target = later
                    .get(&(port, basis))
                    .expect("fold refers to a later output");
                add_fold(surfaces, index, target, guard, diagram);
            }
            later.insert(key, index);
        }
    }

    #[test]
    fn spatial_column_order_preserves_seam_witnesses() {
        let mut graph = crate::GalleryItem::OneDYoked
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection")
            .fix_shadowed_faces();
        graph
            .set_block_kind(IVec3::ZERO, crate::BlockKind::T)
            .unwrap();
        let positions = graph
            .blocks()
            .map(|block| block.pos().to_array())
            .collect::<BTreeSet<_>>();
        let mut extended = graph.clone();
        for (z, kind) in [
            (0, crate::BlockKind::Port),
            (1, crate::BlockKind::Cube(crate::CubeKind::ZXZ)),
            (2, crate::BlockKind::Port),
        ] {
            extended.add_block(crate::Block::new(IVec3::new(64, 0, z), kind));
        }
        for z in 0..2 {
            extended.add_pipe(crate::Pipe::new(
                IVec3::new(64, 0, z),
                crate::Direction::ZPLUS,
            ));
        }
        extended
            .set_port_role([64, 0, 0], crate::PortRole::Input)
            .unwrap();
        extended
            .set_port_role([64, 0, 2], crate::PortRole::Output)
            .unwrap();
        let build = |source: &crate::BlockGraph| {
            let limits = ModuleCertificationLimits::DEFAULT;
            surface_space(source, limits)
        };
        let original = build(&graph);
        let extended = build(&extended);
        // The disconnected wire changes the dominant extent from Z to X.
        assert!(
            original
                .columns
                .iter()
                .any(|(column, index)| extended.columns[column] != *index)
        );
        let witnesses = |space: &GuardedSurfaceSpace| {
            // Both sources are unguarded, so decision IDs are shared constants.
            assert!(space.topology.diagram.nodes().is_empty());
            let columns = space
                .columns
                .iter()
                .map(|(&column, &index)| (index, column))
                .collect::<BTreeMap<_, _>>();
            space
                .rows
                .iter()
                .filter_map(|row| {
                    let terms = row
                        .terms()
                        .iter()
                        .map(|&(column, value)| ((columns[&(column / 2)], column % 2), value))
                        .collect::<BTreeMap<_, _>>();
                    let original_terms = terms
                        .keys()
                        .filter(|(column, _)| {
                            let position = match column {
                                SurfaceColumn::Node(position)
                                | SurfaceColumn::Edge(position, _) => position,
                            };
                            positions.contains(position)
                        })
                        .count();
                    assert!(
                        original_terms == 0 || original_terms == terms.len(),
                        "a seam witness must not mix disconnected components"
                    );
                    (original_terms != 0).then_some((row.active, terms))
                })
                .collect::<Vec<_>>()
        };
        // Keep exact row order and all physical coordinates, including the
        // prepared resource. Equality of the correlation span is insufficient.
        assert_eq!(witnesses(&original), witnesses(&extended));
    }

    #[test]
    fn selective_fill_preserves_terminal_resource_reference() {
        let graph = crate::GalleryItem::T
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection")
            .fix_shadowed_faces();
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&graph, limits);
        // Synthetic rows below deliberately use independent original coordinates.
        space.coordinates = SurfaceCoordinates::default();
        let column = |position| space.node_components(position)[0][0].0;
        // Z anticommutes with both choices of this X/Y selective site.
        let selective = column(space.topology.resolves[0].0.to_array()) + 1;
        let output = column([0, 0, 2]);
        let resource = column([1, 0, 0]);
        let input = column([0, 0, 0]);
        let interior = column([0, 0, 1]);
        let row = |columns: &[usize]| {
            BooleanRow::from_terms(ONE, columns.iter().map(|&column| (column, ONE)))
        };
        let mut rows = BooleanRowSpace::new(
            vec![
                row(&[selective, output, resource]),
                row(&[selective, input, interior]),
                row(&[selective, output]),
            ],
            &mut space.topology.diagram,
        )
        .unwrap();
        space.fill_selective_site(&mut rows, 0).unwrap();
        let frame = rows
            .eliminate_column(output, &mut space.topology.diagram)
            .unwrap();
        // The shortest fill pivot would instead leave output+input+interior,
        // changing the reference by the surviving prepared-resource readout.
        assert_eq!(frame.active, ONE);
        assert_eq!(
            frame.terms(),
            row(&[output, resource, input, interior]).terms()
        );
        let remaining = rows.into_rows(&mut space.topology.diagram).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].active, ONE);
        assert_eq!(remaining[0].terms(), row(&[resource]).terms());
    }

    #[test]
    fn availability_releases_preserve_conditional_kernels_and_readout_quotients() {
        use bloq_utils::boolean::BooleanDecisionDiagram;

        fn canonical<'a>(
            rows: impl Iterator<Item = &'a BooleanRow>,
            diagram: &BooleanDecisionDiagram,
            assignment: usize,
        ) -> [u16; 14] {
            let evaluate =
                |root| diagram.evaluate(root, |variable| assignment & (1 << variable) != 0);
            let mut basis = [0u16; 14];
            for row in rows.filter(|row| evaluate(row.active)) {
                let mut bits = 0u16;
                for &(column, coefficient) in row.terms() {
                    assert!(
                        column < basis.len(),
                        "availability tag escaped into a witness"
                    );
                    if evaluate(coefficient) {
                        bits |= 1 << column;
                    }
                }
                while bits != 0 {
                    let pivot = bits.trailing_zeros() as usize;
                    if basis[pivot] == 0 {
                        basis[pivot] = bits;
                        break;
                    }
                    bits ^= basis[pivot];
                }
            }
            for pivot in (0..basis.len()).rev() {
                for previous in 0..pivot {
                    if basis[previous] & (1 << pivot) != 0 {
                        basis[previous] ^= basis[pivot];
                    }
                }
            }
            basis
        }

        let mut orders = Vec::new();
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    for d in 0..4 {
                        let order = [a, b, c, d];
                        if order.into_iter().collect::<BTreeSet<_>>().len() == 4 {
                            orders.push(order);
                        }
                    }
                }
            }
        }
        for case in 0..12 {
            let mut original = BooleanDecisionDiagram::default();
            let a = original.make_node(0, ZERO, ONE).unwrap();
            let b = original.make_node(1, ZERO, ONE).unwrap();
            let xor = original.apply(BooleanOp::Xor, a, b).unwrap();
            let not_a = original.negate(a).unwrap();
            let coefficients = [ZERO, ONE, a, b, xor, not_a];
            let mut seed = case as u64 + 17;
            let rows = (0..6)
                .map(|index| {
                    let mut row = BooleanRow::new([ONE, a, b, xor][(case + index) % 4]);
                    for column in 0..8 {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        row.set(
                            column,
                            coefficients[(seed >> 32) as usize % coefficients.len()],
                        );
                    }
                    // Independent source witnesses protect the full relation,
                    // including cancellation invisible in physical support.
                    row.set(8 + index, ONE);
                    row
                })
                .collect::<Vec<_>>();
            let constraints = [
                (AvailabilityKey::Feedback(0), vec![(0, ONE), (3, a)]),
                (AvailabilityKey::Feedback(1), vec![(1, a), (1, b)]),
                (AvailabilityKey::Feedback(2), vec![(2, ONE), (2, ONE)]),
                (AvailabilityKey::Feedback(3), vec![(0, b)]),
            ];
            for order in &orders {
                let mut diagram = original.clone();
                let (mut state, mut available) =
                    GuardedAvailability::new(rows.clone(), &constraints, 14, &[], &mut diagram)
                        .unwrap();
                let mut pending = (0..4)
                    .map(AvailabilityKey::Feedback)
                    .collect::<BTreeSet<_>>();
                let mut readouts = GuardedPivots::default();
                for cut in 0..=4 {
                    let mut expected = rows.clone();
                    for (key, terms) in &constraints {
                        if pending.contains(key) {
                            eliminate_boolean_rows(&mut expected, &mut diagram, |row, diagram| {
                                terms.iter().try_fold(ZERO, |sum, &(column, gate)| {
                                    let term =
                                        diagram.apply(BooleanOp::And, gate, row.get(column))?;
                                    diagram.apply(BooleanOp::Xor, sum, term)
                                })
                            })
                            .unwrap();
                        }
                    }
                    for (&column, &owner) in &readouts.owners {
                        let gate = readouts.rows.row(owner).unwrap().active;
                        eliminate_boolean_rows(&mut expected, &mut diagram, |row, diagram| {
                            diagram.apply(BooleanOp::And, gate, row.get(column))
                        })
                        .unwrap();
                    }
                    for assignment in 0..4 {
                        assert_eq!(
                            canonical(available.rows(), &diagram, assignment),
                            canonical(expected.iter(), &diagram, assignment),
                            "case={case}, order={order:?}, cut={cut}, assignment={assignment}",
                        );
                    }
                    if cut == 1 {
                        // A previously available relation may be reclaimed
                        // while unreleased constraint pivots still retain it.
                        let row = available.rows().next().cloned();
                        if let Some(row) = row {
                            let columns = row
                                .terms()
                                .iter()
                                .map(|&(column, _)| column)
                                .collect::<Vec<_>>();
                            let (_, added) = readouts
                                .insert_residual::<false>(row, columns.into_iter(), &mut diagram)
                                .unwrap();
                            for (column, gate) in added {
                                available
                                    .eliminate_column_when_sparse(column, gate, &mut diagram)
                                    .unwrap();
                            }
                        }
                    }
                    if cut < 4 {
                        pending.remove(&AvailabilityKey::Feedback(order[cut]));
                        state
                            .release(
                                [AvailabilityKey::Feedback(order[cut])],
                                &mut diagram,
                                |mut row, diagram| {
                                    readouts.project(&mut row, diagram)?;
                                    if !row.terms().is_empty() {
                                        available.push(row, diagram)?;
                                    }
                                    Ok(())
                                },
                            )
                            .unwrap();
                    }
                }
            }
        }
    }

    #[test]
    fn forward_readout_pivots_project_like_full_reduction() {
        use bloq_utils::boolean::BooleanDecisionDiagram;

        let mut diagram = BooleanDecisionDiagram::default();
        diagram.make_node(0, ZERO, ONE).unwrap();
        let x = diagram.make_node(1, ZERO, ONE).unwrap();
        let not_x = diagram.negate(x).unwrap();
        let rows = [
            BooleanRow::from_terms(ONE, [(0, ONE), (2, ONE)]),
            BooleanRow::from_terms(ONE, [(2, ONE)]),
            BooleanRow::from_terms(x, [(1, ONE), (3, ONE)]),
            BooleanRow::from_terms(not_x, [(1, ONE), (4, ONE)]),
            BooleanRow::from_terms(ONE, [(3, ONE), (4, ONE)]),
            BooleanRow::from_terms(x, [(5, ONE)]),
        ];
        let mut full = GuardedPivots::default();
        let mut forward = GuardedPivots::default();
        for source in rows {
            let mut a = source.clone();
            let mut b = source;
            full.project(&mut a, &mut diagram).unwrap();
            forward.project(&mut b, &mut diagram).unwrap();
            assert_eq!((a.active, a.terms()), (b.active, b.terms()));
            let columns = a
                .terms()
                .iter()
                .map(|&(column, _)| column)
                .collect::<Vec<_>>();
            let (_, added_a) = full
                .insert_residual::<true>(a, columns.iter().copied(), &mut diagram)
                .unwrap();
            let (_, added_b) = forward
                .insert_residual::<false>(b, columns.into_iter(), &mut diagram)
                .unwrap();
            assert_eq!(added_a, added_b);
        }
        assert_eq!(full.rows.row(full.owners[&0]).unwrap().get(2), ZERO);
        assert_eq!(forward.rows.row(forward.owners[&0]).unwrap().get(2), ONE);
        for active in [ONE, x, not_x] {
            for bits in 0..1usize << 6 {
                let query = BooleanRow::from_terms(
                    active,
                    (0..6)
                        .filter(|column| bits & (1 << column) != 0)
                        .map(|column| (column, ONE)),
                );
                let mut a = query.clone();
                let mut b = query;
                full.project(&mut a, &mut diagram).unwrap();
                forward.project(&mut b, &mut diagram).unwrap();
                assert_eq!(
                    (a.active, a.terms()),
                    (b.active, b.terms()),
                    "active={active:?}, bits={bits}"
                );
            }
        }
        let before = full
            .rows
            .decisions_mut()
            .map(|root| *root)
            .collect::<Vec<_>>();
        assert!(
            diagram.collect_garbage(
                full.rows
                    .decisions_mut()
                    .chain(forward.rows.decisions_mut())
            ) > 0
        );
        let after = full
            .rows
            .decisions_mut()
            .map(|root| *root)
            .collect::<Vec<_>>();
        assert!(before.iter().zip(after).any(|(old, new)| *old != new));
        for bits in 0..1usize << 6 {
            let query = BooleanRow::from_terms(
                ONE,
                (0..6)
                    .filter(|column| bits & (1 << column) != 0)
                    .map(|column| (column, ONE)),
            );
            let mut a = query.clone();
            let mut b = query;
            full.project(&mut a, &mut diagram).unwrap();
            forward.project(&mut b, &mut diagram).unwrap();
            assert_eq!(
                (a.active, a.terms()),
                (b.active, b.terms()),
                "after collection, bits={bits}"
            );
        }
    }

    #[test]
    fn unavailable_feedback_preserves_even_target_cancellations() {
        let graph = crate::GalleryItem::CNOT
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection");
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&graph, limits);
        let ports = graph
            .blocks()
            .filter(|block| block.kind().is_port())
            .take(2)
            .map(|block| crate::FeedbackTarget {
                pauli: PauliBasis::X,
                target: block.pos(),
                direction: None,
            })
            .collect::<Vec<_>>();
        let source = space.rows.clone();
        let mut paths = BTreeMap::new();
        for row in source {
            let left = space.feedback_coefficient(&row, &ports[..1]).unwrap() == ONE;
            let right = space.feedback_coefficient(&row, &ports[1..]).unwrap() == ONE;
            paths.entry((left, right)).or_insert(row);
        }
        let commuting = paths.remove(&(true, true)).unwrap_or_else(|| {
            let mut row = paths.remove(&(true, false)).unwrap();
            row.xor_scaled(&paths[&(false, true)], ONE, &mut space.topology.diagram)
                .unwrap();
            row
        });
        assert_eq!(
            space.feedback_coefficient(&commuting, &ports[..1]).unwrap(),
            ONE
        );
        for targets in [&ports[..], &[ports[0], ports[0]][..]] {
            assert_eq!(
                space.feedback_coefficient(&commuting, targets).unwrap(),
                ZERO
            );
            let mut terms = Vec::new();
            for target in targets {
                for variant in &space.local[&target.target.to_array()] {
                    terms.extend(
                        space
                            .feedback_support(target, variant)
                            .unwrap()
                            .into_iter()
                            .map(|column| (column, variant.guard)),
                    );
                }
            }
            let column_weights = space
                .coordinates
                .support_weights(&mut space.topology.diagram)
                .unwrap();
            let (_, available) = GuardedAvailability::new(
                vec![commuting.clone()],
                &[(AvailabilityKey::Feedback(0), terms)],
                2 * space.columns.len(),
                &column_weights,
                &mut space.topology.diagram,
            )
            .unwrap();
            assert_eq!(available.len(), 1);
            assert_eq!(available.rows().next().unwrap().terms(), commuting.terms());
        }
    }

    #[test]
    fn readout_timing_learns_fixed_times_and_resets_after_collection() {
        let program = crate::parse_blog_program_to_ast(include_str!(
            "../../../docs/fixtures/conditional_cz_strip.blog"
        ))
        .unwrap();
        let program = crate::lower_blog_graph_ast_deferred(&program).unwrap();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = GuardedSurfaceSpace::new(
            GuardedTopology::new(&linked.graph.fix_shadowed_faces(), limits).unwrap(),
            &linked.sites,
            limits,
        )
        .unwrap();
        let names = space
            .topology
            .variables
            .iter()
            .filter_map(|variable| match variable {
                crate::GuardedVariable::Outcome(name) => Some(name.clone()),
                crate::GuardedVariable::Branch { .. } => None,
            })
            .enumerate()
            .map(|(index, name)| (name, 2 * space.columns.len() + index))
            .collect::<Vec<_>>();
        let a = space
            .topology
            .condition(&crate::Expr::Var(names[0].0.clone()));
        let b = space
            .topology
            .condition(&crate::Expr::Var(names[1].0.clone()));
        let different = space.topology.diagram.apply(BooleanOp::Xor, a, b).unwrap();
        let same = space.topology.diagram.negate(different).unwrap();
        space.topology.domain = space
            .topology
            .diagram
            .apply(BooleanOp::And, space.topology.domain, same)
            .unwrap();
        let target = crate::FeedbackTarget {
            pauli: PauliBasis::X,
            target: IVec3::new(0, 0, -1),
            direction: None,
        };
        let mut actions = space.topology.source.actions();
        actions.push(Action::Feedback {
            targets: vec![target],
            condition: Some(crate::Expr::Var(names[0].0.clone())),
        });
        let mut doubled = actions.clone();
        doubled.push(Action::Feedback {
            targets: vec![target, target],
            condition: Some(crate::Expr::Var(names[2].0.clone())),
        });
        let mut known = HashMap::new();
        let mut cached: Option<ReadoutTiming> = None;
        for step in 0..=names.len() {
            if cached
                .as_ref()
                .is_none_or(|timing| timing.generation != space.topology.diagram.generation())
            {
                cached = Some(
                    space
                        .readout_timing(&names, &known, &doubled, false)
                        .unwrap(),
                );
            } else {
                cached
                    .as_mut()
                    .unwrap()
                    .refresh(&mut space.topology.diagram)
                    .unwrap();
            }
            let cached = cached.as_mut().unwrap();
            let mut fresh = space
                .readout_timing(&names, &known, &actions, false)
                .unwrap();
            assert_eq!(cached.variables, fresh.variables);
            assert_eq!(cached.columns, fresh.columns, "step {step}");
            for row in &space.rows {
                cached.include(row, &mut space.topology.diagram).unwrap();
                fresh.include(row, &mut space.topology.diagram).unwrap();
                assert_eq!(
                    cached
                        .row(row, names[0].1, &mut space.topology.diagram)
                        .unwrap(),
                    fresh
                        .row(row, names[0].1, &mut space.topology.diagram)
                        .unwrap(),
                );
            }
            assert_eq!(cached.columns, fresh.columns);
            let root = space
                .local
                .values()
                .flatten()
                .find(|site| site.guard != ONE)
                .unwrap()
                .guard;
            cached.decision(root, &mut space.topology.diagram).unwrap();
            let spent = space.topology.diagram.steps();
            cached.decision(root, &mut space.topology.diagram).unwrap();
            assert_eq!(
                space.topology.diagram.steps(),
                spent + 1,
                "cached domain restriction"
            );
            if step == names.len() {
                let diagram = &mut space.topology.diagram;
                diagram
                    .charge(diagram.limits().max_steps - diagram.steps())
                    .unwrap();
                for root in [ZERO, ONE, root] {
                    let error = cached.decision(root, diagram).unwrap_err();
                    assert_eq!(error.resource, "Boolean work steps");
                }
            }
            if let Some((name, _)) = names.get(step) {
                let time = [7, 3, 11][step];
                cached
                    .learn([(name.as_str(), time)], &mut space.topology.diagram)
                    .unwrap();
                known.insert(name.clone(), time);
            }
            if step == 1 {
                space.topology.diagram.make_node(99, ZERO, ONE).unwrap();
                let generation = space.topology.diagram.generation();
                space.collect_readout_roots(std::iter::empty()).unwrap();
                assert_ne!(space.topology.diagram.generation(), generation);
            }
        }
    }

    #[test]
    fn readout_control_times_determine_live_coefficients_on_the_source_domain() {
        use bloq_utils::boolean::BooleanDecisionDiagram;

        let mut diagram = BooleanDecisionDiagram::default();
        let functions = (0..16)
            .map(|table| {
                let bit = |index| if table & (1 << index) == 0 { ZERO } else { ONE };
                let low = diagram.make_node(1, bit(0), bit(1)).unwrap();
                let high = diagram.make_node(1, bit(2), bit(3)).unwrap();
                diagram.make_node(0, low, high).unwrap()
            })
            .collect::<Vec<_>>();
        // Every two-variable activation/coefficient, with each nonconstant
        // source domain and both finite and unavailable variable times.
        for domain in 1..15 {
            for active in 0..16 {
                for coefficient in 0..16 {
                    let row =
                        BooleanRow::from_terms(functions[active], [(0, functions[coefficient])]);
                    for variables in [[1, 2], [2, 1], [i64::MIN, i64::MAX]] {
                        let mut timing = ReadoutTiming::new(
                            Vec::new(),
                            variables.to_vec(),
                            functions[domain],
                            diagram.generation(),
                        );
                        let result = timing.controls(&row, &mut diagram).unwrap();
                        let care = domain & active;
                        if care == 0 {
                            assert!(result.is_none());
                            continue;
                        }
                        let (time, columns) = result.unwrap();
                        assert_eq!(
                            columns,
                            if care & coefficient == 0 {
                                vec![]
                            } else {
                                vec![0]
                            }
                        );
                        // Outcomes available at the reported time must determine
                        // activation and, when active, the physical coefficient.
                        for left in 0..4 {
                            for right in 0..4 {
                                if domain & (1 << left) == 0 || domain & (1 << right) == 0 {
                                    continue;
                                }
                                if variables.iter().enumerate().any(|(variable, &ready)| {
                                    ready <= time && ((left ^ right) & (1 << (1 - variable))) != 0
                                }) {
                                    continue;
                                }
                                let left_active = active & (1 << left) != 0;
                                let right_active = active & (1 << right) != 0;
                                assert_eq!(left_active, right_active);
                                if left_active {
                                    assert_eq!(
                                        coefficient & (1 << left) != 0,
                                        coefficient & (1 << right) != 0
                                    );
                                }
                            }
                        }
                        // Correlated y may be unavailable: x still determines
                        // both activation x and coefficient y when x == y.
                        if domain == 9 && active == 12 && coefficient == 10 {
                            assert_eq!(time, variables[0]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn early_readout_unlocks_a_shorter_witness_before_late_candidates_are_committed() {
        for (condition, symbolic_kernel) in [("a", false), ("a ^ c", false), ("a ^ c", true)] {
            let other_time = if symbolic_kernel { 20 } else { 1 };
            let mut source = String::from("BLOG 1.0\nmodule main {\n");
            for (index, (x, z, kind)) in [
                (0, 0, "X"),
                (2, 1, "X"),
                (4, 10, "X"),
                (6, 2, "XY"),
                (8, other_time, "X"),
                (10, 2, "X"),
            ]
            .into_iter()
            .enumerate()
            {
                let id = 2 * index;
                source += &format!(
                    "in p{index}: data = {id}\n{id}: Port [{x},0,{}] role=input\n{}: {kind} [{x},0,{z}]\n{id} -> +Z\n",
                    z - 1,
                    id + 1,
                );
            }
            source += &format!(
                "a = measure 1\nb = measure 3\nc = measure 9\nresolve 7 if {condition}\n}}\n"
            );
            let ast = crate::parse_blog_program_to_ast(&source).unwrap();
            let graph = crate::lower_blog_graph_ast_deferred(&ast).unwrap();
            let limits = ModuleCertificationLimits::DEFAULT;
            let mut space = surface_space(&graph, limits);
            let guard = if symbolic_kernel {
                space.topology.condition(&crate::Expr::Var("a".into()))
            } else {
                space.topology.resolves[0].1
            };
            let absent = space.topology.diagram.negate(guard).unwrap();
            let column = |position| space.node_components(position)[0][0].0;
            let early = column([0, 0, 0]);
            let measured = column([2, 0, 1]);
            let late = column([4, 0, 10]);
            let selective = column(if symbolic_kernel {
                [10, 0, 2]
            } else {
                [6, 0, 2]
            });
            let other = column([8, 0, other_time]);
            // b's late witness shortens when a control or kernel coefficient becomes known.
            space.rows = vec![
                BooleanRow::from_terms(ONE, [(early, ONE)]),
                BooleanRow::from_terms(ONE, [(other, ONE)]),
                BooleanRow::from_terms(ONE, [(measured, ONE), (late, ONE)]),
                BooleanRow::from_terms(
                    ONE,
                    [(late, ONE), (selective, ONE), (selective + 1, absent)],
                ),
            ];
            space.plan_causal_readouts::<true, true>().unwrap();
            let b = space
                .surfaces
                .iter()
                .find(|surface| {
                    matches!(
                        &surface.kind, GuardedSurfaceKind::Readout { name, .. } if name == "b"
                    )
                })
                .unwrap();
            assert_eq!(
                b.row.get(late),
                ZERO,
                "b must use the newly unlocked early witness"
            );
            assert_eq!(b.row.get(selective), ONE, "condition {condition}");
        }
    }

    #[test]
    fn unrelated_readout_tiers_do_not_repeat_matrix_solves() {
        fn plan_steps(count: usize, staggered: bool) -> usize {
            let mut source = String::from("BLOG 1.0\nmodule main {\n");
            for index in 0..=count {
                let x = 2 * index;
                let z = if staggered { index } else { 0 };
                let kind = if index == count { "XY" } else { "X" };
                source += &format!(
                    "in p{index}: data = {}\n{}: Port [{x},0,{}] role=input\n{}: {kind} [{x},0,{z}]\n{} -> +Z\n",
                    2 * index,
                    2 * index,
                    z as i64 - 1,
                    2 * index + 1,
                    2 * index,
                );
                if index < count {
                    source += &format!("m{index} = measure {}\n", 2 * index + 1);
                }
            }
            source += &format!("resolve {} if m{}\n}}\n", 2 * count + 1, count - 1);
            let ast = crate::parse_blog_program_to_ast(&source).unwrap();
            let graph = crate::lower_blog_graph_ast_deferred(&ast).unwrap();
            let limits = ModuleCertificationLimits::DEFAULT;
            let mut space = surface_space(&graph, limits);
            let before = space.topology.diagram.steps();
            space.plan_causal_readouts::<true, true>().unwrap();
            space.topology.diagram.steps() - before
        }
        let same_time = plan_steps(32, false);
        let different_times = plan_steps(32, true);
        assert!(
            different_times < 2 * same_time,
            "unrelated time tiers inflated planning work: {same_time} -> {different_times}"
        );
    }

    #[test]
    fn readout_reclamation_uses_known_names_under_partial_activation() {
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&crate::BlockGraph::new(), limits);
        let guard = space.topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let absent = space.topology.diagram.negate(guard).unwrap();
        // This readout has no physical support: its only valid pivot names an
        // earlier corrected parity. Outside its activation retain that parity.
        let readout = BooleanRow::from_terms(guard, [(4, ONE), (5, ONE)]);
        let rows = vec![
            BooleanRow::from_terms(ONE, [(4, ONE), (5, ONE)]),
            BooleanRow::from_terms(ONE, [(0, ONE), (4, ONE), (6, ONE)]),
        ];
        let mut rows = BooleanRowSpace::new(rows, &mut space.topology.diagram).unwrap();
        space
            .reclaim_readouts(
                &mut rows,
                &mut GuardedPivots::default(),
                vec![readout],
                Some(&[]),
            )
            .unwrap();
        let next = rows.rows().find(|row| row.get(0) == ONE).unwrap();
        assert_eq!(next.get(4), absent);
        assert_eq!(next.get(5), guard);
        assert_eq!(next.get(6), ONE);
    }

    /// A named merge repeated by a later unnamed merge between the same
    /// patches is read at its own layer. A witness through both merges would
    /// have constant parity; feedback on the first merge must not move the
    /// witness later either.
    #[test]
    fn named_merge_readout_stops_before_a_later_repeated_merge() {
        for feedback in [false, true] {
            let mut source = String::from("BLOG 1.0\n");
            for (wire, (x, top)) in [(0, "X"), (1, "X"), (3, "Port")].into_iter().enumerate() {
                let id = 4 * wire;
                source += &format!(
                    "{id}: Port [{x},0,0]\n{}: XZX [{x},0,1]\n{}: XZX [{x},0,2]\n{}: {top} [{x},0,3]\n\
                     [{x},0,0] -> +Z\n[{x},0,1] -> +Z\n[{x},0,2] -> +Z\n",
                    id + 1,
                    id + 2,
                    id + 3,
                );
            }
            source += "[0,0,1] -> +X\n[0,0,2] -> +X\nm = measure [0,0,1] -> +X\n";
            if feedback {
                source += "feedback X [0,0,1]\n";
            }
            let graph = crate::BlockGraph::from_blog_text(&source).unwrap();
            let surfaces = graph.stabilizers().unwrap();
            let readout = &surfaces
                .iter()
                .find(|row| row.measurement_name() == Some("m"))
                .unwrap()
                .stabilizer;
            let latest = readout
                .interior_nodes
                .iter()
                .filter(|&(_, &pauli)| pauli != crate::Pauli::I)
                .map(|(position, _)| position.z)
                .chain(
                    readout
                        .interior_edges
                        .iter()
                        .filter(|&(_, &pauli)| pauli != crate::Pauli::I)
                        .map(|((left, right), _)| left.z.max(right.z)),
                )
                .max();
            assert_eq!(latest, Some(1), "feedback={feedback}");
        }
    }

    #[test]
    fn reclaimed_readouts_preserve_full_relations_on_every_reachable_selection() {
        use bloq_utils::boolean::BooleanDecisionDiagram;

        fn readout_times(space: &mut GuardedSurfaceSpace) -> HashMap<String, i64> {
            let actions = space.topology.source.actions();
            let names = actions
                .iter()
                .filter_map(|action| match action {
                    Action::Measure { name, .. } => Some(name.clone()),
                    _ => None,
                })
                .enumerate()
                .map(|(index, name)| (name, 2 * space.columns.len() + index))
                .collect::<Vec<_>>();
            let mut known = space
                .topology
                .variables
                .iter()
                .filter_map(|variable| match variable {
                    crate::GuardedVariable::Outcome(name)
                        if !names.iter().any(|(other, _)| other == name) =>
                    {
                        Some((name.clone(), i64::MIN))
                    }
                    _ => None,
                })
                .collect::<HashMap<_, _>>();
            for index in 0..space.surfaces.len() {
                let GuardedSurfaceKind::Readout { name, .. } = &space.surfaces[index].kind else {
                    continue;
                };
                let name = name.clone();
                let own = names.iter().find(|(other, _)| other == &name).unwrap().1;
                let mut timing = space
                    .readout_timing(&names, &known, &actions, false)
                    .unwrap();
                let time = timing
                    .row(&space.surfaces[index].row, own, &mut space.topology.diagram)
                    .unwrap();
                known.insert(name, time);
            }
            known
        }

        fn augmented(
            surface: &GuardedSurface,
            roots: &[DecisionId],
            first_feedback: usize,
        ) -> BooleanRow {
            let mut row = surface.row.clone();
            row.active = roots[row.active.0];
            row.map_coefficients(|value| Ok(roots[value.0])).unwrap();
            for &(ordinal, value) in &surface.feedbacks {
                row.set(first_feedback + ordinal as usize, roots[value.0]);
            }
            row
        }

        let conditional = crate::parse_blog_program_to_ast(include_str!(
            "../../../docs/fixtures/conditional_cz_strip.blog"
        ))
        .unwrap();
        let programs = [
            crate::GalleryItem::THTH,
            crate::GalleryItem::TComparison,
            crate::GalleryItem::CCZInjectedAnd,
            crate::GalleryItem::CCZInjectedMaj,
            crate::GalleryItem::CCZGateTeleport,
            crate::GalleryItem::ToffoliFromAndDelayedCZ,
            crate::GalleryItem::ThreeBitAdder,
            crate::GalleryItem::PhaseGradientK4,
            crate::GalleryItem::OneDYoked,
            crate::GalleryItem::YMemory,
        ]
        .map(crate::GalleryItem::build)
        .into_iter()
        .chain([crate::lower_blog_graph_ast_deferred(&conditional).unwrap()]);
        for (program_index, (program, reclaim_limit)) in programs
            .flat_map(|program| [0, 64, usize::MAX].map(move |limit| (program.clone(), limit)))
            .enumerate()
        {
            let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
            let graph = linked.graph.fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let new_space = || {
                GuardedSurfaceSpace::new(
                    GuardedTopology::new(&graph, limits).unwrap(),
                    &linked.sites,
                    limits,
                )
                .unwrap()
            };
            let mut actual = new_space();
            actual
                .plan_causal_readouts_with_fast_path::<true, true, true>(reclaim_limit)
                .unwrap();
            expand_output_folds(&mut actual.surfaces, &mut actual.topology.diagram);
            let mut expected = new_space();
            expected.plan_causal_readouts::<false, false>().unwrap();
            let actual_times = readout_times(&mut actual);
            let expected_times = readout_times(&mut expected);
            for (name, time) in &actual_times {
                assert!(
                    *time <= expected_times[name],
                    "case {program_index}, {name}: reclaimed readout completes at {time}, full at {}",
                    expected_times[name],
                );
            }
            assert_eq!(actual.columns, expected.columns);
            assert_eq!(actual.surfaces.len(), expected.surfaces.len());
            let names = graph
                .actions()
                .into_iter()
                .filter_map(|action| match action {
                    Action::Measure { name, .. } => Some(name),
                    _ => None,
                })
                .enumerate()
                .map(|(index, name)| (name, 2 * actual.columns.len() + index))
                .collect::<BTreeMap<_, _>>();
            let mut diagram = BooleanDecisionDiagram::default();
            let actual_roots = import_decisions(&actual.topology.diagram, &mut diagram);
            let expected_roots = import_decisions(&expected.topology.diagram, &mut diagram);
            let domain = actual_roots[actual.topology.domain.0];
            assert_eq!(domain, expected_roots[expected.topology.domain.0]);

            // Conservative guard costs depend on the generator presentation,
            // so equal relations can choose different physical representatives.
            // Preserve every named and feedback coordinate, then prove the whole
            // reclaimed family lies in the independent full planner's relation.
            let first_feedback = 2 * actual.columns.len() + names.len();
            let mut reference = BooleanRowSpace::new(
                expected
                    .surfaces
                    .iter()
                    .map(|surface| augmented(surface, &expected_roots, first_feedback))
                    .collect(),
                &mut diagram,
            )
            .unwrap();
            let mut residual = BooleanRowSpace::new(
                actual
                    .surfaces
                    .iter()
                    .map(|surface| augmented(surface, &actual_roots, first_feedback))
                    .collect(),
                &mut diagram,
            )
            .unwrap();
            let columns = reference
                .columns()
                .chain(residual.columns())
                .collect::<BTreeSet<_>>();
            for column in columns {
                let pivot = reference.eliminate_column(column, &mut diagram).unwrap();
                residual
                    .reduce_column(column, &pivot, &mut diagram)
                    .unwrap();
            }
            for row in residual.rows() {
                let care = diagram.apply(BooleanOp::And, domain, row.active).unwrap();
                for &(_, value) in row.terms() {
                    assert_eq!(
                        diagram.apply(BooleanOp::And, care, value).unwrap(),
                        ZERO,
                        "case {program_index}: reclaimed row leaves the full source relation"
                    );
                }
            }

            let mut same = |left: DecisionId, right: DecisionId, label: &str| {
                let delta = diagram
                    .apply(
                        BooleanOp::Xor,
                        actual_roots[left.0],
                        expected_roots[right.0],
                    )
                    .unwrap();
                let reachable = diagram.apply(BooleanOp::And, domain, delta).unwrap();
                assert_eq!(reachable, ZERO, "{}: {label}", program.root().name);
            };
            let mut known = BTreeSet::new();
            for (actual, ordered_expected) in actual.surfaces.iter().zip(&expected.surfaces) {
                let expected = if let GuardedSurfaceKind::OutputFrame { port, basis, .. } =
                    &actual.kind
                {
                    expected.surfaces.iter().find(|surface| matches!(&surface.kind, GuardedSurfaceKind::OutputFrame { port: other, basis: other_basis, .. } if port == other && basis == other_basis)).unwrap()
                } else {
                    ordered_expected
                };
                match (&actual.kind, &expected.kind) {
                    (
                        GuardedSurfaceKind::Readout { name, folds },
                        GuardedSurfaceKind::Readout {
                            name: expected_name,
                            ..
                        },
                    ) => {
                        assert_eq!(name, expected_name);
                        let folds = folds.iter().cloned().collect::<BTreeMap<_, _>>();
                        for folded in folds.keys() {
                            assert!(
                                known.contains(folded),
                                "case {program_index}, {name}: only previous readouts may be folded"
                            );
                        }
                        for (other, &column) in &names {
                            assert_eq!(
                                actual.row.get(column),
                                if other == name {
                                    ONE
                                } else {
                                    folds.get(other).copied().unwrap_or(ZERO)
                                },
                                "case {program_index}, {name}: named projection matches its correction equation"
                            );
                        }
                        known.insert(name.clone());
                        same(actual.row.active, expected.row.active, "readout activation");
                        continue;
                    }
                    (
                        GuardedSurfaceKind::OutputFrame { port, basis, .. },
                        GuardedSurfaceKind::OutputFrame {
                            port: expected_port,
                            basis: expected_basis,
                            ..
                        },
                    ) => assert_eq!((port, basis), (expected_port, expected_basis)),
                    (GuardedSurfaceKind::LogicalReadout, GuardedSurfaceKind::LogicalReadout) => {}
                    _ => panic!("{}: surface role changed", program.root().name),
                }
                same(actual.row.active, expected.row.active, "activation");
                for &(column, _) in actual.row.terms().iter().chain(expected.row.terms()) {
                    same(
                        actual.row.get(column),
                        expected.row.get(column),
                        "physical/named coefficient",
                    );
                }
                let feedbacks = actual.feedbacks.iter().copied().collect::<BTreeMap<_, _>>();
                let expected_feedbacks = expected
                    .feedbacks
                    .iter()
                    .copied()
                    .collect::<BTreeMap<_, _>>();
                for ordinal in feedbacks.keys().chain(expected_feedbacks.keys()) {
                    same(
                        feedbacks.get(ordinal).copied().unwrap_or(ZERO),
                        expected_feedbacks.get(ordinal).copied().unwrap_or(ZERO),
                        "source feedback coefficient",
                    );
                }
            }
        }
    }

    #[test]
    fn injective_named_certificate_handles_guards_and_rejects_kernel() {
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&crate::BlockGraph::new(), limits);
        assert_eq!(space.topology.domain, ONE);
        let x = space.topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let not_x = space.topology.diagram.negate(x).unwrap();
        let names = [("m".to_owned(), 2)];
        let unknown = names.iter().collect::<Vec<_>>();
        let guarded = BooleanRowSpace::new(
            vec![
                BooleanRow::from_terms(x, [(0, ONE), (2, ONE)]),
                BooleanRow::from_terms(not_x, [(1, ONE), (2, ONE)]),
            ],
            &mut space.topology.diagram,
        )
        .unwrap();
        assert!(
            space
                .injective_projection(&guarded.rows().cloned().collect::<Vec<_>>(), 2, 1)
                .unwrap()
        );
        assert!(
            !space
                .injective_projection(&[BooleanRow::new(x)], 2, 1)
                .unwrap()
        );
        let fast = space
            .injective_named_candidates(&guarded, &[0, 1], &unknown, 2, 3)
            .unwrap()
            .unwrap()
            .remove(0)
            .unwrap();
        let full = space
            .reduce_named_rows(guarded, [2].into_iter(), &[], true, &[], &mut Vec::new())
            .unwrap();
        let expected = space.named_row(&full, 2).unwrap();
        assert_eq!(
            (fast.active, fast.terms()),
            (expected.active, expected.terms())
        );
        assert_eq!((fast.get(0), fast.get(1), fast.get(2)), (x, not_x, ONE));

        let kernel = BooleanRowSpace::new(
            vec![
                BooleanRow::from_terms(ONE, [(0, ONE), (2, ONE)]),
                BooleanRow::from_terms(ONE, [(1, ONE), (2, ONE)]),
            ],
            &mut space.topology.diagram,
        )
        .unwrap();
        assert!(
            space
                .injective_named_candidates(&kernel, &[0, 1], &unknown, 2, 3)
                .unwrap()
                .is_none()
        );

        assert!(
            !space
                .injective_projection(&kernel.rows().cloned().collect::<Vec<_>>(), 2, 1)
                .unwrap()
        );
        let conditional_kernel = [
            BooleanRow::from_terms(ONE, [(2, ONE)]),
            BooleanRow::from_terms(ONE, [(2, ONE), (3, x)]),
        ];
        assert!(
            !space
                .injective_projection(&conditional_kernel, 2, 2)
                .unwrap()
        );

        let remaining = space.topology.diagram.limits().max_steps - space.topology.diagram.steps();
        space.topology.diagram.charge(remaining - 7).unwrap();
        let before = space.topology.diagram.steps();
        assert!(matches!(
            space.injective_named_candidates(&kernel, &[0, 1], &unknown, 2, 3),
            Err(BooleanResourceError {
                resource: "Boolean work steps",
                ..
            })
        ));
        assert!(space.topology.diagram.steps() > before);
    }

    #[test]
    fn persistent_causal_constraints_match_fresh_projection() {
        for program in [
            crate::GalleryItem::THTH.build(),
            crate::GalleryItem::CCZInjectedAnd.build(),
            crate::GalleryItem::ThreeBitAdder.build(),
        ] {
            let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
            let graph = linked.graph.fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let mut space = GuardedSurfaceSpace::new(
                GuardedTopology::new(&graph, limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap();
            let representative = space.topology.project(ONE).unwrap();
            let zx = ZXGraph::from_block_graph_for_analysis(&representative).unwrap();
            let physical_columns = 2 * space.columns.len();
            let mut source = space.rows.clone();
            // Independent witnesses compare the exact row transformations, not
            // merely their physical spans; named readout coordinates are linear
            // functions of these witnesses, including the crossing presentation.
            for (index, row) in source.iter_mut().enumerate() {
                row.set(physical_columns + index, ONE);
            }
            let columns = physical_columns + source.len();
            let selectors = space
                .topology
                .resolves
                .iter()
                .rev()
                .map(|(position, _)| position.to_array())
                .collect::<Vec<_>>();
            let mut persistent = source.clone();
            space.exclude_outputs(&mut persistent, &zx).unwrap();
            let mut filled = BTreeSet::new();
            for end in [0, selectors.len() / 2, selectors.len()] {
                let resolved = selectors[..end].iter().copied().collect::<BTreeSet<_>>();
                let newly_resolved = resolved.difference(&filled).copied().collect();
                space
                    .fill_selective(&mut persistent, &newly_resolved)
                    .unwrap();
                filled = resolved.clone();
                let mut fresh = source.clone();
                space.fill_selective(&mut fresh, &resolved).unwrap();
                space.exclude_outputs(&mut fresh, &zx).unwrap();
                let actual = reduce_boolean_rows(
                    persistent.clone(),
                    0..columns,
                    &mut space.topology.diagram,
                )
                .unwrap();
                let expected =
                    reduce_boolean_rows(fresh.clone(), 0..columns, &mut space.topology.diagram)
                        .unwrap();
                let rows = |rows: Vec<BooleanRow>| {
                    rows.into_iter()
                        .map(|row| (row.active, row.into_terms()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    rows(actual),
                    rows(expected),
                    "{}: {end} known selectors",
                    program.root().name
                );
                let names = (physical_columns..columns).step_by(3).collect::<Vec<_>>();
                let expected_named = reduce_boolean_rows(
                    fresh,
                    names.iter().copied().chain(0..columns),
                    &mut space.topology.diagram,
                )
                .unwrap()
                .into_iter()
                .filter(|row| names.iter().any(|&column| row.get(column) != ZERO))
                .collect();
                let remaining =
                    BooleanRowSpace::new(persistent.clone(), &mut space.topology.diagram).unwrap();
                let actual_named = space
                    .reduce_named_rows(
                        remaining,
                        names.iter().copied(),
                        &[],
                        true,
                        &[],
                        &mut Vec::new(),
                    )
                    .unwrap()
                    .into_rows(&mut space.topology.diagram)
                    .unwrap();
                assert_eq!(
                    rows(actual_named),
                    rows(expected_named),
                    "{}: {end} selectors, named pivots",
                    program.root().name
                );
            }
        }
    }

    #[test]
    fn junction_node_feedback_matches_source_wire_on_every_crossing_path() {
        let source = crate::BlockGraph::from_blog_text(
            "BLOG 1.0
            0: Port [0,0,-1] role=input
            1: ZXZ [0,0,0]
            2: Port [0,0,1] role=output
            3: Port [1,0,0] role=output
            0 -> +Z
            1 -> +Z
            1 -> +X
            feedback Z 1
            ",
        )
        .unwrap();
        let mut directed = source.clone();
        let mut actions = directed.actions();
        let Action::Feedback { targets, .. } = &mut actions[0] else {
            unreachable!()
        };
        targets[0].direction = Some(crate::Direction::ZPLUS);
        directed.set_actions(actions).unwrap();
        #[cfg(feature = "verify")]
        {
            // The independent source interpreter inserts the Pauli on the
            // outgoing temporal wire. It never reads a reconstructed centre.
            let (_, expected) = crate::verify::LogicalVerifier::new(&directed)
                .unwrap()
                .instantiate(&BTreeMap::new())
                .unwrap();
            crate::verify::LogicalVerifier::new(&source)
                .unwrap()
                .verify(&expected.unwrap(), 1, 0)
                .unwrap();
        }
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&source, limits);
        let zx = ZXGraph::from_block_graph_for_analysis(&source).unwrap();
        let node = zx.node_at(IVec3::ZERO).unwrap();
        assert_eq!(node.kind, NodeKind::X);
        let target = crate::FeedbackTarget {
            target: IVec3::ZERO,
            pauli: PauliBasis::Z,
            direction: None,
        };
        let mut coefficients = Vec::new();
        for pair in [
            [IVec3::Z, IVec3::X],
            [IVec3::X, -IVec3::Z],
            [-IVec3::Z, IVec3::Z],
        ] {
            let mut row = BooleanRow::default();
            for port in pair {
                for column in [
                    SurfaceColumn::Edge([0; 3], port.to_array()),
                    SurfaceColumn::Edge(port.to_array(), [0; 3]),
                ] {
                    row.set(2 * space.columns[&column], ONE);
                }
            }
            let materialized = space.materialize_row(&row, &zx, |root| root == ONE);
            assert!(zx.contains_stabilizer_support(&materialized));
            let expected = DecisionId(usize::from(pair.contains(&IVec3::Z)));
            let actual = space.feedback_coefficient(&row, &[target]).unwrap();
            assert_eq!(actual, expected, "crossing pair {pair:?}");
            assert_eq!(
                space
                    .feedback_coefficient(
                        &row,
                        &[crate::FeedbackTarget {
                            direction: Some(crate::Direction::ZPLUS),
                            ..target
                        }],
                    )
                    .unwrap(),
                expected,
            );
            coefficients.push(actual);
        }
        assert_eq!(
            space
                .topology
                .diagram
                .apply(BooleanOp::Xor, coefficients[0], coefficients[1])
                .unwrap(),
            coefficients[2],
        );
    }

    #[test]
    fn constant_feedback_work_respects_an_exhausted_budget() {
        let graph = crate::GalleryItem::CNOT
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection");
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut space = surface_space(&graph, limits);
        let target = graph
            .blocks()
            .find(|block| block.kind().is_port())
            .unwrap()
            .pos();
        let targets = [crate::FeedbackTarget {
            pauli: PauliBasis::X,
            target,
            direction: None,
        }];
        let mut row = BooleanRow::default();
        let support = space
            .feedback_support(&targets[0], &space.local[&target.to_array()][0])
            .unwrap();
        row.set(support[0], ONE);
        let actions = [Action::Feedback {
            targets: targets.to_vec(),
            condition: None,
        }];
        let columns = space.index_feedbacks(&actions).unwrap();
        assert_eq!(
            space.feedbacks::<true>(&row, &actions, &columns).unwrap(),
            vec![(0, ONE)]
        );
        assert!(space.topology.diagram.nodes().is_empty());
        let remaining = space.topology.diagram.limits().max_steps - space.topology.diagram.steps();
        space.topology.diagram.charge(remaining).unwrap();
        assert!(matches!(
            space.feedbacks::<true>(&row, &actions, &columns),
            Err(BooleanResourceError {
                resource: "Boolean work steps",
                ..
            })
        ));
        assert!(matches!(
            space.feedback_coefficient(&row, &targets),
            Err(BooleanResourceError {
                resource: "Boolean work steps",
                ..
            })
        ));
    }

    fn assert_terminal_boundaries(
        plan: &mut GuardedReadoutPlan,
        zx: &ZXGraph,
        outcome: bool,
        label: &str,
    ) {
        expand_output_folds(&mut plan.surfaces, &mut plan.topology.diagram);
        let scalar = super::super::RuntimeStabilizerBasis::for_output_frames(zx.clone()).unwrap();
        let fills = plan
            .topology
            .resolves
            .iter()
            .map(|&(position, root)| {
                let NodeKind::Selective(kind) = zx.node_at(position).unwrap().kind else {
                    unreachable!()
                };
                let basis = if plan.topology.evaluate_source(root, |_| outcome) {
                    kind.pauli_if_true()
                } else {
                    kind.pauli_if_false()
                };
                (position, basis)
            })
            .collect::<Vec<_>>();
        let filled = scalar.apply_selective_fills(&fills).unwrap();
        let expected = filled
            .derive_output_correction_surfaces(&zx.output_ports())
            .unwrap();
        let actual = plan
            .surfaces
            .iter()
            .enumerate()
            .filter(|(_, recipe)| matches!(recipe.kind, GuardedSurfaceKind::OutputFrame { .. }))
            .filter_map(|(index, _)| {
                plan.materialize_surface(index, filled.zx_graph(), |_| outcome)
            })
            .collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len(), "{label}, outcome={outcome}");
        for surface in actual {
            assert!(
                expected
                    .iter()
                    .any(|(_, reference)| reference.port_stabilizer == surface.port_stabilizer),
                "{label}, outcome={outcome}: terminal boundary {:?}",
                surface.port_stabilizer,
            );
        }
    }

    #[test]
    fn terminal_witnesses_match_scalar_input_and_resource_operators() {
        let conditional = crate::parse_blog_program_to_ast(
            r#"
BLOG 1.0
module main {
  in enable
  in a: data = 0
  in b: data = 1
  out a_out: data = 2
  out b_out: data = 3
  0: Port [0, 0, 0]
  1: Port [1, 0, 0]
  2: Port [0, 0, 2]
  3: Port [1, 0, 2]
  branch yoke {
    false {
      10: XZX [0, 0, 1]
      11: XZX [1, 0, 1]
      [0, 0, 0] -> +Z
      [0, 0, 1] -> +Z
      [1, 0, 0] -> +Z
      [1, 0, 1] -> +Z
    }
    true {
      12: XZX [0, 0, 1]
      13: XZX [1, 0, 1]
      [0, 0, 0] -> +Z
      [0, 0, 1] -> +Z
      [1, 0, 0] -> +Z
      [1, 0, 1] -> +Z
      [0, 0, 1] -> +X
    }
  }
  resolve yoke if enable
}
"#,
        )
        .unwrap();
        let conditional = crate::lower_blog_graph_ast_deferred(&conditional).unwrap();
        let conditional = crate::flatten_module_definition(&conditional, conditional.root(), "")
            .unwrap()
            .graph;
        for (label, graph) in [
            (
                "yoked",
                crate::GalleryItem::OneDYoked
                    .build()
                    .materialize_root_graph()
                    .expect("gallery flat projection"),
            ),
            ("conditional yoke", conditional),
            (
                "T",
                crate::GalleryItem::T
                    .build()
                    .materialize_root_graph()
                    .expect("gallery flat projection"),
            ),
            (
                "T with Y",
                crate::GalleryItem::TWithPreparedY
                    .build()
                    .materialize_root_graph()
                    .expect("gallery flat projection"),
            ),
        ] {
            let graph = graph.fix_shadowed_faces();
            let limits = ModuleCertificationLimits::DEFAULT;
            let mut space = surface_space(&graph, limits);
            space.plan_causal_readouts::<true, true>().unwrap();
            assert_output_folds_match_dense(&mut space);
            let mut plan = space.into_readout_plan().unwrap();
            for outcome in [false, true] {
                let selected = graph
                    .project_branches_deferred(plan.topology.branches.iter().map(
                        |(_, target, root)| {
                            (*target, plan.topology.evaluate_source(*root, |_| outcome))
                        },
                    ))
                    .unwrap();
                let zx = ZXGraph::from_block_graph_for_analysis(&selected).unwrap();
                assert_terminal_boundaries(&mut plan, &zx, outcome, label);
            }
        }
    }

    #[test]
    fn input_normalization_preserves_prepared_resource_operators() {
        let graph = crate::GalleryItem::OneDYoked
            .build()
            .materialize_root_graph()
            .expect("gallery flat projection")
            .fix_shadowed_faces();
        let mut prepared = graph.clone();
        prepared
            .set_block_kind(IVec3::ZERO, crate::BlockKind::T)
            .unwrap();
        let mut all_prepared = prepared.clone();
        for x in 1..6 {
            all_prepared
                .set_block_kind(IVec3::new(x, 0, 0), crate::BlockKind::T)
                .unwrap();
        }
        for turns in 0..4 {
            let rotate = |source: &crate::BlockGraph| {
                source
                    .rotate_about_origin(crate::UDirection::Z, turns)
                    .unwrap()
            };
            let graph = rotate(&graph);
            let zx = ZXGraph::from_block_graph_for_analysis(&graph).unwrap();
            let boundaries = |source: &crate::BlockGraph| {
                let limits = ModuleCertificationLimits::DEFAULT;
                let mut plan = surface_space(source, limits).plan_readouts().unwrap();
                expand_output_folds(&mut plan.surfaces, &mut plan.topology.diagram);
                plan.surfaces
                    .iter()
                    .enumerate()
                    .filter(|(_, recipe)| {
                        matches!(recipe.kind, GuardedSurfaceKind::OutputFrame { .. })
                    })
                    .filter_map(|(index, _)| {
                        plan.materialize_surface(index, &zx, |_| unreachable!())
                    })
                    .map(|surface| surface.port_stabilizer)
                    .collect::<Vec<_>>()
            };
            let ordinary = boundaries(&graph);
            let protected = boundaries(&rotate(&prepared));
            // T and Port have identical local flow rows. With all inputs prepared,
            // no input normalization occurs. Both erased-input relations touch the
            // first resource, so preparing only that input must keep those same
            // witnesses. Reducing through either relation would change its operator.
            let unnormalized = boundaries(&rotate(&all_prepared));
            assert_eq!(protected.len(), 10, "{turns} quarter turns");
            assert_eq!(protected, unnormalized, "{turns} quarter turns");
            assert_ne!(ordinary, unnormalized, "{turns} quarter turns");
        }
    }

    #[test]
    fn guarded_planner_preserves_closed_logical_readouts() {
        for gallery in [
            crate::GalleryItem::XMemory,
            crate::GalleryItem::YMemory,
            crate::GalleryItem::Stability,
        ] {
            let source = gallery
                .build()
                .materialize_root_graph()
                .expect("gallery flat projection");
            for graph in [source.clone(), source.flip_xz_basis().unwrap()] {
                let zx = ZXGraph::from_block_graph_for_analysis(&graph).unwrap();
                let limits = ModuleCertificationLimits::DEFAULT;
                let topology = GuardedTopology::new(&graph, limits).unwrap();
                let space = GuardedSurfaceSpace::new(topology, &HashMap::new(), limits).unwrap();
                let space = space.plan_readouts().unwrap();
                assert_eq!(space.surfaces.len(), 1, "{gallery:?}");
                assert!(matches!(
                    space.surfaces[0].kind,
                    GuardedSurfaceKind::LogicalReadout
                ));
                let actual = space
                    .materialize_surface(0, &zx, |_| unreachable!())
                    .unwrap();
                assert!(!actual.paulis.is_identity(), "{gallery:?}");
            }
        }
    }

    #[test]
    fn conditional_composition_preserves_every_cz_strip_correlation() {
        let ast = crate::parse_blog_program_to_ast(include_str!(
            "../../../docs/fixtures/conditional_cz_strip.blog"
        ))
        .unwrap();
        let program = crate::lower_blog_graph_ast_deferred(&ast).unwrap();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let topology = GuardedTopology::new(
            &linked.graph,
            ModuleCertificationLimits {
                max_guarded_domain_size: 64,
                ..ModuleCertificationLimits::DEFAULT
            },
        )
        .unwrap();
        let mut space =
            GuardedSurfaceSpace::new(topology, &linked.sites, ModuleCertificationLimits::DEFAULT)
                .unwrap();
        let mut branches = Vec::new();
        for mask in 0..8 {
            let variables = (0..3)
                .map(|index| (format!("enable{index}"), mask & (1 << index) != 0))
                .collect();
            let assignments = space
                .topology
                .branches
                .iter()
                .enumerate()
                .map(|(index, (_, target, _))| (*target, mask & (1 << index) != 0));
            let graph = linked.graph.project_branches_deferred(assignments).unwrap();
            let zx = ZXGraph::from_block_graph_for_analysis(&graph).unwrap();
            let actual = super::super::modular::canonical_external_basis(
                space.evaluate(&zx, &variables),
                zx.total_ids(),
            );
            let expected = zx.to_signed_external_generator_table();
            assert_eq!(actual, expected, "mask {mask}");
            branches.push((zx, variables));
        }
        space.plan_causal_readouts::<true, false>().unwrap();
        assert_eq!(space.surfaces.len(), 8);
        assert!(
            space.rows.is_empty(),
            "planning consumes its working relation"
        );
        let before = space.topology.diagram.nodes().len();
        space.limits.max_witness_nodes = before;
        space
            .topology
            .diagram
            .make_node(usize::MAX, ZERO, ONE)
            .unwrap();
        space.check_readout_budget(std::iter::empty()).unwrap();
        assert_eq!(space.topology.diagram.nodes().len(), before);
        let space = space.into_readout_plan().unwrap();
        for (zx, variables) in branches {
            for surface in 0..space.surfaces.len() {
                assert!(
                    space
                        .materialize_surface(surface, &zx, |name| variables[name])
                        .is_some()
                );
            }
        }
    }

    #[test]
    fn guarded_planner_preserves_the_adders_causal_readout_order() {
        let program = crate::GalleryItem::ThreeBitAdder.build();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let topology = GuardedTopology::new(
            &linked.graph,
            ModuleCertificationLimits {
                max_guarded_domain_size: 64,
                ..ModuleCertificationLimits::DEFAULT
            },
        )
        .unwrap();
        let space =
            GuardedSurfaceSpace::new(topology, &linked.sites, ModuleCertificationLimits::DEFAULT)
                .unwrap();
        let space = space.plan_readouts().unwrap();
        let mut known = BTreeSet::new();
        for surface in &space.surfaces {
            if let GuardedSurfaceKind::Readout { name, folds } = &surface.kind {
                assert!(folds.iter().all(|(name, _)| known.contains(name)));
                assert!(known.insert(name.clone()));
            }
        }
        assert_eq!(
            known.len(),
            linked
                .graph
                .actions()
                .iter()
                .filter(|action| matches!(action, Action::Measure { .. }))
                .count()
        );

        // Force collection inside planning, while the working basis and output
        // pivots are still live. Compare exact Boolean functions, not samples.
        const WITNESS_LIMIT: usize = 512;
        let mut collected = GuardedSurfaceSpace::new(
            GuardedTopology::new(&linked.graph, ModuleCertificationLimits::DEFAULT).unwrap(),
            &linked.sites,
            ModuleCertificationLimits {
                max_witness_nodes: WITNESS_LIMIT,
                ..ModuleCertificationLimits::DEFAULT
            },
        )
        .unwrap();
        for variable in 1000..1000 + 2 * WITNESS_LIMIT {
            collected
                .topology
                .diagram
                .make_node(variable, ZERO, ONE)
                .unwrap();
        }
        let mut collected = collected.plan_readouts().unwrap();
        assert!(collected.topology.diagram.nodes().len() <= WITNESS_LIMIT);
        assert_eq!(collected.columns, space.columns);
        let mut canonical = bloq_utils::boolean::BooleanDecisionDiagram::default();
        let before = import_decisions(&space.topology.diagram, &mut canonical);
        let after = import_decisions(&collected.topology.diagram, &mut canonical);
        assert_eq!(space.surfaces.len(), collected.surfaces.len());
        for (left, right) in space.surfaces.iter().zip(&collected.surfaces) {
            assert_same_surface(
                &remap_surface(left.clone(), &before),
                &remap_surface(right.clone(), &after),
            );
        }
        collected.max_witness_nodes = 0;
        let position = IVec3::from_array(*collected.local.keys().min().unwrap());
        assert!(matches!(
            collected.local_cases(0, position, ONE),
            Err(BlockGraphError::Stabilizer(
                StabilizerError::ResourceLimited { limit: 0, .. }
            ))
        ));
    }
}
