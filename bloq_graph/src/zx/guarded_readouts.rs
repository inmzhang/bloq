//! Frozen causal recipes and bounded local views for physical lowering.
//!
//! Planning owns the working relation and may collect Boolean decisions.
//! This stage retains only recipes and local incidence; physical consumers may
//! now hold decision ids. Dense ZX rows are materialized only for diagnostics.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use bloq_utils::boolean::{
    BooleanDecisionDiagram, BooleanOp, DECISION_FALSE as ZERO, DECISION_TRUE as ONE, DecisionId,
};
use glam::IVec3;
use smallvec::SmallVec;

use super::guarded_surfaces::{
    GuardedSurface, GuardedSurfaceKind, SurfaceColumn, SurfaceCoordinates, SurfaceProjection,
};
use super::{NodeKind, Stabilizer, StabilizerGenerator, StabilizerRowKind, ZXGraph};
use crate::{BlockGraphError, GuardedTopology, Pauli, StabilizerError};

type CaseImages = crate::FxHashMap<
    (DecisionId, DecisionId, SmallVec<[DecisionId; 2]>),
    Arc<[(Vec<bool>, DecisionId)]>,
>;

#[derive(Debug, Default)]
pub(super) struct LocalQueryCache {
    images: CaseImages,
    terms: usize,
}

/// A binding pass shares frozen geometry and coefficients. Its temporary
/// Boolean functions and cached local images stay in one decision arena.
#[doc(hidden)]
#[derive(Debug)]
pub struct LocalSurfaceQueries<'a> {
    pub diagram: &'a mut BooleanDecisionDiagram,
    pub domain: DecisionId,
    surfaces: &'a [GuardedSurface],
    coordinates: &'a SurfaceCoordinates,
    local: &'a crate::FxHashMap<[i32; 3], Vec<LocalTopology>>,
    query_cache: &'a mut LocalQueryCache,
    case_limit: usize,
    max_witness_nodes: usize,
}

#[derive(Clone, Copy)]
enum LocalBit {
    Constant(bool),
    Query(usize),
}

impl GuardedReadoutPlan {
    /// Derive source action prerequisites from the frozen causal recipes.
    /// Local cases preserve support and endpoint frames without listing joint
    /// branch assignments. This diagnostic consumes the same bounded queries as
    /// physical binding and never collects while its decision ids are live.
    pub(crate) fn action_dependencies(
        &mut self,
    ) -> Result<Vec<(usize, usize, crate::ActionDependency)>, BlockGraphError> {
        self.action_dependencies_impl(true)
    }

    fn action_dependencies_impl(
        &mut self,
        prune_fixed: bool,
    ) -> Result<Vec<(usize, usize, crate::ActionDependency)>, BlockGraphError> {
        use crate::{Action, ActionDependency, GuardedVariable};

        let mut names = BTreeMap::new();
        let mut resolves = BTreeMap::new();
        let mut targets = BTreeMap::new();
        for node in self.topology.source.action_graph().ordered_nodes() {
            match &node.action {
                Action::Measure { name, .. } | Action::Let { name, .. } => {
                    names.insert(name.clone(), node.ordinal)
                }
                Action::Resolve { target, .. } => resolves.insert(target.to_array(), node.ordinal),
                Action::Branch { target, .. } => targets.insert(target.to_array(), node.ordinal),
                _ => continue,
            };
        }
        let branches = self
            .topology
            .branches
            .iter()
            .filter_map(|(name, target, _)| {
                targets
                    .get(&target.to_array())
                    .map(|&ordinal| (name.clone(), ordinal))
            })
            .collect::<BTreeMap<_, _>>();
        // Only physical branch owners and selective endpoints can add
        // dependencies here. Keep the upstream owner map for every branch
        // (including common cuts), and query all constrained domains. In a
        // flat full domain skip a fixed site only if even the entire image
        // of its Pauli coordinates fits within the case limit.
        let prune =
            prune_fixed && self.topology.site_branches.is_empty() && self.topology.domain == ONE;
        let inspect = prune.then(|| {
            let bits = self.case_limit.checked_ilog2().unwrap_or(0) as usize;
            self.local
                .iter()
                .filter(|(_, variants)| {
                    variants.iter().any(|v| {
                        v.selector.is_some() || v.guard != ONE || 2 * v.columns().count() > bits
                    })
                })
                .map(|(&position, _)| position)
                .collect::<rustc_hash::FxHashSet<_>>()
        });
        let mut edges = Vec::new();
        for index in 0..self.surfaces.len() {
            let surface = &self.surfaces[index];
            let GuardedSurfaceKind::Readout { name, folds } = &surface.kind else {
                continue;
            };
            let consumer = names[name];
            // A fold consumes the decoded parity. Geometry and fill guards do not.
            let domain = self.topology.domain;
            let diagram = &mut self.topology.diagram;
            for (predecessor, guard) in folds {
                if diagram.constrain(*guard, domain)? != ZERO {
                    edges.push((
                        names[predecessor],
                        consumer,
                        ActionDependency::ReadoutParity,
                    ));
                }
            }
            for &(ordinal, guard) in &surface.feedbacks {
                if diagram.constrain(guard, domain)? != ZERO {
                    edges.push((
                        ordinal as usize,
                        consumer,
                        ActionDependency::FeedbackAnticommutation,
                    ));
                }
            }
            for position in self.support_sites_matching(index, |p| {
                inspect.as_ref().is_none_or(|sites| sites.contains(p))
            }) {
                let cases =
                    self.local_queries()
                        .local_patterns(index, IVec3::from_array(position), ONE)?;
                if !cases.is_empty() {
                    // Even a constant selector must choose the physical owner
                    // before a record in that branch can be read.
                    for &variable in self
                        .topology
                        .site_branches
                        .get(&position)
                        .into_iter()
                        .flatten()
                    {
                        let GuardedVariable::Branch { name, .. } =
                            &self.topology.variables[variable]
                        else {
                            unreachable!("structural selector")
                        };
                        let predecessor = branches[name];
                        edges.push((predecessor, consumer, ActionDependency::BranchSupport));
                    }
                    if cases.iter().any(|(_, case)| case.selective.is_some())
                        && let Some(&predecessor) = resolves.get(&position)
                    {
                        edges.push((predecessor, consumer, ActionDependency::SelectiveSupport));
                    }
                }
            }
        }
        edges.sort_by_key(|&(from, to, reason)| (from, to, reason as u8));
        edges.dedup();
        Ok(edges)
    }
}

/// Position-based Pauli support consumed by physical gateways. Edge values use
/// the frame of their first endpoint; a reverse lookup is deliberately distinct.
/// Each directed endpoint pair occurs once.
/// Neither a dense ZX id space nor a global stabilizer sign is required here.
#[doc(hidden)]
pub trait SurfaceSupport {
    fn node_pauli(&self, position: IVec3) -> Pauli;
    fn port_pauli(&self, position: IVec3) -> Pauli;
    fn edge_pauli(&self, source: IVec3, target: IVec3) -> Option<Pauli>;
    fn edges(&self) -> impl Iterator<Item = ((IVec3, IVec3), Pauli)>;

    /// Directed edges owned by sorted source positions, or every edge if absent.
    fn owned_edges(
        &self,
        positions: Option<&[IVec3]>,
    ) -> impl Iterator<Item = ((IVec3, IVec3), Pauli)> {
        self.edges().filter(move |((source, _), _)| {
            positions.is_none_or(|positions| {
                positions
                    .binary_search_by_key(&source.to_array(), IVec3::to_array)
                    .is_ok()
            })
        })
    }
}

impl SurfaceSupport for Stabilizer {
    fn node_pauli(&self, position: IVec3) -> Pauli {
        self.interior_nodes
            .get(&position)
            .copied()
            .unwrap_or(Pauli::I)
    }

    fn port_pauli(&self, position: IVec3) -> Pauli {
        self.port_stabilizer
            .get(&position)
            .copied()
            .unwrap_or(Pauli::I)
    }

    fn edge_pauli(&self, source: IVec3, target: IVec3) -> Option<Pauli> {
        self.interior_edges.get(&(source, target)).copied()
    }

    fn edges(&self) -> impl Iterator<Item = ((IVec3, IVec3), Pauli)> {
        self.interior_edges
            .iter()
            .map(|(&edge, &pauli)| (edge, pauli))
    }
}

/// One center and its incident edges, with no allocation proportional to the
/// enclosing graph. The center's nonlinear crossing component is reconstructed
/// from these arms after evaluating the final symbolic row.
#[doc(hidden)]
#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct LocalPauliSurface {
    position: IVec3,
    center: Pauli,
    port: bool,
    edges: Vec<((IVec3, IVec3), Pauli)>,
}

impl SurfaceSupport for LocalPauliSurface {
    fn node_pauli(&self, position: IVec3) -> Pauli {
        if position == self.position {
            self.center
        } else {
            Pauli::I
        }
    }

    fn port_pauli(&self, position: IVec3) -> Pauli {
        if self.port {
            self.node_pauli(position)
        } else {
            Pauli::I
        }
    }

    fn edge_pauli(&self, source: IVec3, target: IVec3) -> Option<Pauli> {
        self.edges
            .iter()
            .find(|(edge, _)| *edge == (source, target))
            .map(|(_, pauli)| *pauli)
    }

    fn edges(&self) -> impl Iterator<Item = ((IVec3, IVec3), Pauli)> {
        self.edges.iter().copied()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct LocalArm {
    pub column: usize,
    pub target: IVec3,
    pub reversed: bool,
    pub hadamard: bool,
}

#[derive(Debug)]
pub(super) struct LocalTopology {
    pub guard: DecisionId,
    pub kind: NodeKind,
    /// Only an armless variant needs an independent center coordinate.
    pub center: Option<usize>,
    pub arms: Box<[LocalArm]>,
    pub selector: Option<DecisionId>,
}

impl LocalTopology {
    fn columns(&self) -> impl Iterator<Item = usize> + '_ {
        self.center
            .into_iter()
            .chain(self.arms.iter().map(|arm| arm.column))
    }
}

/// A completed readout plan. Construction consumes the correlation space, so
/// an unplanned relation cannot reach physical binding or be planned twice.
#[doc(hidden)]
#[derive(Debug)]
pub struct GuardedReadoutPlan {
    pub topology: GuardedTopology,
    pub surfaces: Vec<GuardedSurface>,
    pub(super) columns: Vec<SurfaceColumn>,
    pub(super) coordinates: SurfaceCoordinates,
    pub(super) local: crate::FxHashMap<[i32; 3], Vec<LocalTopology>>,
    pub(super) max_witness_nodes: usize,
    // Cleared whenever the owning physical stage jointly remaps its live ids.
    pub(super) query_cache: LocalQueryCache,
    pub(super) case_limit: usize,
    // Stable ids reference complete source rows, so collection needs no second
    // coefficient inventory. Interner keys are discarded before binding.
    pub(super) fragments: Vec<(usize, Arc<[[i32; 3]]>)>,
    pub(super) fragment_uses: Vec<Vec<usize>>,
}

#[doc(hidden)]
#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
pub struct GuardedLocalSurface {
    pub guard: DecisionId,
    pub surface: LocalPauliSurface,
    pub selective: Option<bool>,
}

/// Concrete Pauli values in a site's native arm order. The variant fixes
/// the geometry, orientation and Hadamard frame of every arm. A pattern is
/// a complete cache key within one site and plan, even across collections.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LocalSurfacePattern {
    variant: usize,
    paulis: SmallVec<[Pauli; 6]>,
    isolated: bool,
    pub selective: Option<bool>,
}

impl LocalSurfacePattern {
    /// Only a nonzero center with no supported arm can need a dynamic anchor.
    pub fn may_need_anchor(&self) -> bool {
        self.isolated && self.paulis[0] != Pauli::I
    }
}

impl GuardedReadoutPlan {
    pub(super) fn share_module_queries(
        &mut self,
        module_sites: &BTreeMap<[i32; 3], usize>,
    ) -> Result<(), BlockGraphError> {
        self.topology.diagram.charge(self.columns.len())?;
        self.topology.diagram.charge(module_sites.len())?;
        // Split a single owner by x to reuse query pieces in the same site order.
        let first_owner = module_sites.values().next();
        let split_owner = first_owner.is_some()
            && module_sites
                .values()
                .all(|owner| Some(owner) == first_owner);
        // A small slab amortizes each fixed-parity Compose edge over several
        // neighboring sites. Adaptive rows keep x-level boundaries so that a
        // change of selector at one site does not invalidate its neighbors.
        let slab_width = if self.topology.variables.is_empty() {
            8
        } else {
            1
        };
        let column_groups = self
            .columns
            .iter()
            .map(|column| {
                let position = column.source_position();
                (
                    module_sites[&position],
                    split_owner.then_some(position[0].div_euclid(slab_width)),
                )
            })
            .collect::<Vec<_>>();
        let mut coordinate_groups =
            crate::FxHashMap::<usize, BTreeMap<(usize, Option<i32>), Vec<[i32; 3]>>>::default();
        self.topology
            .diagram
            .charge(column_groups.len().saturating_mul(4))?;
        for (column, &owner) in column_groups.iter().enumerate() {
            crate::CancellationToken::checkpoint()?;
            let position = self.columns[column].source_position();
            for original in [2 * column, 2 * column + 1] {
                if let Some(coordinate) = self.coordinates.bit(original) {
                    coordinate_groups
                        .entry(coordinate)
                        .or_default()
                        .entry(owner)
                        .or_default()
                        .push(position);
                }
            }
        }
        for owners in coordinate_groups.values_mut() {
            for positions in owners.values_mut() {
                sort_positions(positions, &mut self.topology.diagram)?;
            }
        }
        let mut shared = crate::FxHashMap::default();
        let mut retained = 0usize;
        for (surface, query) in self.surfaces.iter().enumerate() {
            self.topology.diagram.charge(query.row.terms().len())?;
            let mut groups = crate::FxHashMap::<(usize, Option<i32>), Vec<_>>::default();
            if query.row.active != ZERO {
                for &(column, coefficient) in query.row.terms() {
                    if let Some(owners) = coordinate_groups.get(&column) {
                        self.topology.diagram.charge(owners.len())?;
                        for &owner in owners.keys() {
                            groups.entry(owner).or_default().push((column, coefficient));
                        }
                    }
                }
            }
            let mut uses = Vec::new();
            let mut groups = groups.into_iter().collect::<Vec<_>>();
            crate::CancellationToken::checkpoint()?;
            let group_count = groups.len();
            self.topology
                .diagram
                .charge(group_count.saturating_mul(group_count.max(1).ilog2() as usize + 1))?;
            groups.sort_unstable_by_key(|(owner, _)| *owner);
            crate::CancellationToken::checkpoint()?;
            for (owner, terms) in groups {
                // Exact coefficients, original owner and contiguous x-slab determine
                // every native half-edge coefficient. Missing coefficients are
                // zero; activation and gateway role also distinguish queries.
                let key = (
                    owner,
                    query.row.active,
                    // Closed observables normalize transport. Frames and
                    // named readouts preserve the physical instrument.
                    std::mem::discriminant(&query.kind),
                    terms,
                );
                self.topology
                    .diagram
                    .charge(key.3.len().saturating_add(usize::from(split_owner)))?;
                let id = if let Some(&id) = shared.get(&key) {
                    id
                } else {
                    crate::CancellationToken::checkpoint()?;
                    let mut positions = Vec::new();
                    for &(coordinate, _) in &key.3 {
                        let owned = &coordinate_groups[&coordinate][&owner];
                        self.topology.diagram.charge(owned.len())?;
                        positions.extend_from_slice(owned);
                    }
                    sort_positions(&mut positions, &mut self.topology.diagram)?;
                    self.topology.diagram.charge(positions.len())?;
                    let id = self.fragments.len();
                    self.fragments.push((surface, positions.into()));
                    // Bound optional interning for large physical fragments.
                    const MAX_SHARED_TERMS: usize = 262_144;
                    let terms = key.3.len().saturating_add(1 + usize::from(split_owner));
                    if terms <= MAX_SHARED_TERMS.saturating_sub(retained) {
                        retained += terms;
                        shared.insert(key, id);
                    }
                    id
                };
                uses.push(id);
            }
            self.fragment_uses.push(uses);
        }
        Ok(())
    }

    /// Sites with an independent center in at least one local topology.
    /// Only these can produce a nonzero pattern without a supported arm.
    pub fn isolated_sites(&self) -> impl Iterator<Item = IVec3> + '_ {
        self.local
            .iter()
            .filter(|(_, variants)| variants.iter().any(|site| site.center.is_some()))
            .map(|(&position, _)| IVec3::from_array(position))
    }

    /// Shared module fragments of this complete source query. Each id retains
    /// exact coefficients, activation, and physical instance identity.
    ///
    /// # Panics
    ///
    /// Panics if `surface` is not part of this plan.
    pub fn query_fragments(&self, surface: usize) -> &[usize] {
        &self.fragment_uses[surface]
    }

    /// Representative source query and supported sites of one shared fragment.
    /// Corrected-parity folds remain on the complete query; physical binding
    /// supplies any gateway transport offsets.
    ///
    /// # Panics
    ///
    /// Panics if `fragment` is not part of this plan.
    pub fn query_fragment(&self, fragment: usize) -> (usize, Arc<[[i32; 3]]>) {
        self.fragments[fragment].clone()
    }

    /// Release raw coefficients after the physical consumer finishes every
    /// direct and fragment use. Activation and decoder metadata remain live.
    ///
    /// # Errors
    /// Returns an error if accounting exceeds its cumulative work limit.
    ///
    /// # Panics
    /// Panics if `surface` is not part of this plan.
    pub fn release_query_coefficients(&mut self, surface: usize) -> Result<(), BlockGraphError> {
        let row = &mut self.surfaces[surface].row;
        self.topology
            .diagram
            .charge(row.terms().len().saturating_add(1))?;
        *row = bloq_utils::boolean::BooleanRow::new(row.active);
        Ok(())
    }

    /// Charged collection work for this plan's arena, tape and owned handles.
    /// Caller-owned handles must be charged separately before collection.
    pub fn collection_work(&mut self) -> usize {
        self.topology
            .diagram
            .nodes()
            .len()
            .saturating_add(self.topology.diagram.witness_collection_work())
            .saturating_add(self.topology.decision_root_count())
            .saturating_add(
                self.surfaces
                    .iter_mut()
                    .flat_map(GuardedSurface::decisions_mut)
                    .count(),
            )
            .saturating_add(
                self.local
                    .values()
                    .flatten()
                    .map(|local| 1 + usize::from(local.selector.is_some()))
                    .sum::<usize>(),
            )
            .saturating_add(self.query_cache.terms)
    }

    /// Remap frozen recipes together with every caller-owned decision id.
    /// Call only between local queries, after their returned cases are consumed.
    /// Optional query images are discarded rather than retaining stale cache keys.
    pub fn collect_garbage<'a>(
        &'a mut self,
        additional: impl IntoIterator<Item = &'a mut DecisionId>,
    ) -> usize {
        self.query_cache.images.clear();
        self.query_cache.terms = 0;
        let mut roots = Vec::new();
        for surface in &mut self.surfaces {
            roots.extend(surface.decisions_mut());
        }
        for local in self.local.values_mut().flatten() {
            roots.push(&mut local.guard);
            roots.extend(local.selector.iter_mut());
        }
        self.topology
            .collect_garbage(roots.into_iter().chain(additional))
    }

    /// Only the requested site's Pauli pattern is materialized. Guards may
    /// still depend on any number of source outcomes. Uniform raw support
    /// excludes its identity branch before partitioning.
    ///
    /// # Errors
    ///
    /// Returns an error if Boolean evaluation or local materialization exceeds its limits.
    ///
    /// # Panics
    ///
    /// Panics if `surface` or `position` is not part of this plan.
    pub fn local_cases(
        &mut self,
        surface: usize,
        position: IVec3,
        enabled: DecisionId,
    ) -> Result<Vec<GuardedLocalSurface>, BlockGraphError> {
        let mut queries = self.local_queries();
        Ok(queries
            .local_patterns(surface, position, enabled)?
            .into_iter()
            .map(|(guard, pattern)| GuardedLocalSurface {
                guard,
                surface: queries.local_surface(position, &pattern),
                selective: pattern.selective,
            })
            .collect())
    }

    /// Borrow the planner's decision arena and reusable query images.
    pub fn local_queries(&mut self) -> LocalSurfaceQueries<'_> {
        LocalSurfaceQueries {
            diagram: &mut self.topology.diagram,
            domain: self.topology.domain,
            surfaces: &self.surfaces,
            coordinates: &self.coordinates,
            local: &self.local,
            query_cache: &mut self.query_cache,
            case_limit: self.case_limit,
            max_witness_nodes: self.max_witness_nodes,
        }
    }

    /// Evaluate a batch without copying source rows or geometry. Returned
    /// decisions belong to the returned arena until imported by the caller.
    pub fn fork_queries<R>(
        &self,
        f: impl FnOnce(&mut LocalSurfaceQueries<'_>) -> R,
    ) -> (R, BooleanDecisionDiagram) {
        let mut diagram = self.topology.diagram.clone();
        let result = f(&mut LocalSurfaceQueries {
            diagram: &mut diagram,
            domain: self.topology.domain,
            surfaces: &self.surfaces,
            coordinates: &self.coordinates,
            local: &self.local,
            query_cache: &mut LocalQueryCache::default(),
            case_limit: self.case_limit,
            max_witness_nodes: self.max_witness_nodes,
        });
        (result, diagram)
    }

    /// Original owners of nonzero compact coordinates, as the union of this
    /// query's sorted fragments. Named-readout coordinates are not physical support.
    pub fn support_sites(&self, surface: usize) -> BTreeSet<[i32; 3]> {
        self.support_sites_matching(surface, |_| true)
    }

    fn support_sites_matching(
        &self,
        surface: usize,
        keep: impl Fn(&[i32; 3]) -> bool,
    ) -> BTreeSet<[i32; 3]> {
        if self.surfaces[surface].row.terms().is_empty() {
            return BTreeSet::new();
        }
        self.fragment_uses[surface]
            .iter()
            .flat_map(|&fragment| self.fragments[fragment].1.iter().copied())
            .filter(keep)
            .collect()
    }

    /// Materialize a frozen recipe for an observed source branch. Diagnostic
    /// callers supply the independent ZX graph and its signed relation.
    ///
    /// # Panics
    ///
    /// Panics if `surface` is out of range or `zx` does not match this plan.
    pub fn materialize_surface(
        &self,
        surface: usize,
        zx: &ZXGraph,
        outcome: impl Fn(&str) -> bool,
    ) -> Option<Stabilizer> {
        self.materialize_surface_with(surface, zx, |bit| {
            self.topology.evaluate_source(bit, &outcome)
        })
    }

    /// Materialize every surface active under one complete assignment of the
    /// topology variables, such as [`GuardedTopology::branch_selection_values`].
    /// Named readouts keep their names; output frames and closed surfaces are
    /// logical rows. Identity rows are omitted.
    pub(crate) fn materialize_surfaces(
        &self,
        zx: &ZXGraph,
        values: &[bool],
    ) -> Vec<StabilizerGenerator> {
        self.iter_materialized_surfaces(zx, values).collect()
    }

    pub(crate) fn iter_materialized_surfaces(
        &self,
        zx: &ZXGraph,
        values: &[bool],
    ) -> impl Iterator<Item = StabilizerGenerator> {
        let evaluate = move |bit| self.topology.diagram.evaluate(bit, |index| values[index]);
        let mut index = None;
        self.surfaces
            .iter()
            .enumerate()
            .filter_map(move |(surface, recipe)| {
                if !evaluate(recipe.row.active) {
                    return None;
                }
                let projection = index.get_or_insert_with(|| SurfaceProjection::new(self, zx));
                let paulis = projection.expand(&recipe.row, zx, evaluate);
                let stabilizer = signed_member(zx, surface, paulis);
                let kind = match &recipe.kind {
                    GuardedSurfaceKind::Readout { name, .. } => {
                        StabilizerRowKind::Measurement { name: name.clone() }
                    }
                    GuardedSurfaceKind::LogicalReadout | GuardedSurfaceKind::OutputFrame { .. } => {
                        StabilizerRowKind::Logical
                    }
                };
                (!stabilizer.paulis.is_identity())
                    .then(|| StabilizerGenerator::new(stabilizer, kind))
            })
    }

    fn materialize_surface_with(
        &self,
        surface: usize,
        zx: &ZXGraph,
        evaluate: impl Fn(DecisionId) -> bool,
    ) -> Option<Stabilizer> {
        let row = &self.surfaces[surface].row;
        evaluate(row.active).then(|| {
            let paulis = super::guarded_surfaces::materialize_row(
                self.columns
                    .iter()
                    .copied()
                    .enumerate()
                    .map(|(index, column)| (column, index)),
                &self.coordinates,
                row,
                zx,
                evaluate,
            );
            signed_member(zx, surface, paulis)
        })
    }
}

fn signed_member(zx: &ZXGraph, surface: usize, paulis: crate::PauliString) -> Stabilizer {
    zx.materialize_member_stabilizer(paulis).unwrap_or_else(|| {
        panic!("frozen surface {surface} must belong to the signed branch relation")
    })
}

/// Sort and deduplicate fragment positions, charging comparison work.
impl LocalSurfaceQueries<'_> {
    /// Query a site without allocating its edge list. Physical consumers
    /// materialize only previously unseen patterns.
    ///
    /// # Errors
    /// Returns the same evaluation and resource errors as [`GuardedReadoutPlan::local_cases`].
    ///
    /// # Panics
    /// Panics if the surface or site is absent.
    pub fn local_patterns(
        &mut self,
        surface: usize,
        position: IVec3,
        enabled: DecisionId,
    ) -> Result<SmallVec<[(DecisionId, LocalSurfacePattern); 1]>, BlockGraphError> {
        let row = &self.surfaces[surface].row;
        let mut output = SmallVec::new();
        for (index, variant) in self.local[&position.to_array()].iter().enumerate() {
            let mut gate = self.diagram.apply(BooleanOp::And, enabled, variant.guard)?;
            gate = self.diagram.apply(BooleanOp::And, gate, row.active)?;
            if gate == ZERO {
                continue;
            }
            let column_count = usize::from(variant.center.is_some()) + variant.arms.len();
            self.diagram
                .charge(2 * column_count + usize::from(variant.selector.is_some()))?;
            // Most sites carry a single scalar times a constant Pauli pattern.
            // On that scalar's support the unique nonidentity case is known,
            // so no Boolean image, cache key or per-bit decoder is needed.
            let mut support = None;
            let mut uniform = true;
            let mut bits = SmallVec::<[DecisionId; 12]>::new();
            for column in variant.columns() {
                for axis in [2 * column, 2 * column + 1] {
                    let root = self.coordinates.get(row, axis);
                    if root != ZERO {
                        uniform &= *support.get_or_insert(root) == root;
                    }
                    bits.push(root);
                }
            }
            let Some(support) = support else { continue };
            if uniform {
                gate = self.diagram.apply(BooleanOp::And, gate, support)?;
                if gate == ZERO {
                    continue;
                }
                if variant.selector.is_none() && self.domain == ONE {
                    GuardedTopology::check_case_count(self.case_limit, 1)?;
                    self.diagram.charge(bits.len() + 1)?;
                    output.push((
                        gate,
                        LocalSurfacePattern {
                            variant: index,
                            paulis: bits
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&[x, z]| Pauli::from_xz(x != ZERO, z != ZERO))
                                .collect(),
                            isolated: variant.center.is_some(),
                            selective: None,
                        },
                    ));
                    continue;
                }
            }
            let mut roots = SmallVec::<[DecisionId; 2]>::new();
            let mut coordinates = SmallVec::<[LocalBit; 12]>::new();
            let mut push_root = |root| {
                let bit = match root {
                    ZERO => LocalBit::Constant(false),
                    ONE => LocalBit::Constant(true),
                    root => {
                        let index = roots
                            .iter()
                            .position(|&existing| existing == root)
                            .unwrap_or_else(|| {
                                roots.push(root);
                                roots.len() - 1
                            });
                        LocalBit::Query(index)
                    }
                };
                coordinates.push(bit);
            };
            for root in bits {
                push_root(root);
            }
            if let Some(selector) = variant.selector {
                push_root(selector);
            }
            let key = (self.domain, gate, roots);
            let cases = if let Some(cases) = self.query_cache.images.get(&key) {
                Arc::clone(cases)
            } else {
                let cases: Arc<[(Vec<bool>, DecisionId)]> = GuardedTopology::partition_cases(
                    self.diagram,
                    self.domain,
                    self.case_limit,
                    &key.2,
                    gate,
                    None,
                )?
                .into();
                let terms = key.2.len()
                    + cases
                        .iter()
                        .map(|(values, _)| values.len() + 1)
                        .sum::<usize>();
                // Bound retained query data; oversized cases bypass the cache.
                const MAX_CACHED_TERMS: usize = 262_144;
                if terms <= MAX_CACHED_TERMS {
                    if self.query_cache.terms + terms > MAX_CACHED_TERMS {
                        self.query_cache.images.clear();
                        self.query_cache.terms = 0;
                    }
                    self.query_cache.images.insert(key, Arc::clone(&cases));
                    self.query_cache.terms += terms;
                }
                cases
            };
            self.diagram.charge(
                cases
                    .len()
                    .saturating_mul(coordinates.len().saturating_add(1)),
            )?;
            for (values, guard) in cases.iter() {
                let bit = |index| match coordinates[index] {
                    LocalBit::Constant(value) => value,
                    LocalBit::Query(index) => values[index],
                };
                output.push((
                    *guard,
                    LocalSurfacePattern {
                        variant: index,
                        paulis: (0..column_count)
                            .map(|i| Pauli::from_xz(bit(2 * i), bit(2 * i + 1)))
                            .collect(),
                        isolated: variant.center.is_some(),
                        selective: variant.selector.map(|_| bit(2 * column_count)),
                    },
                ));
            }
        }
        let observed = self.diagram.nodes().len();
        if observed > self.max_witness_nodes {
            return Err(StabilizerError::ResourceLimited {
                phase: "guarded readout coefficients",
                observed,
                limit: self.max_witness_nodes,
            }
            .into());
        }
        Ok(output)
    }

    /// Reconstruct one concrete center and its oriented edges.
    ///
    /// # Panics
    /// The pattern must belong to this site and plan.
    pub fn local_surface(
        &self,
        position: IVec3,
        pattern: &LocalSurfacePattern,
    ) -> LocalPauliSurface {
        let variant = &self.local[&position.to_array()][pattern.variant];
        debug_assert_eq!(variant.center.is_some(), variant.arms.is_empty());
        // The first arm determines the linear center component. An
        // isolated variant instead queries its independent coordinate.
        let mut center = pattern.paulis[0];
        let paulis = pattern.paulis.iter().copied();
        let cross = match variant.kind {
            NodeKind::X | NodeKind::Z => Some(variant.kind.cross_pauli()),
            _ => None,
        };
        let mut crosses = false;
        let mut edges = Vec::with_capacity(variant.arms.len());
        for (arm, mut value) in variant.arms.iter().zip(paulis) {
            crosses |= cross.is_some_and(|cross| value & cross);
            if value == Pauli::I {
                continue;
            }
            let endpoints = if arm.reversed {
                if arm.hadamard {
                    value = value.flip();
                }
                (arm.target, position)
            } else {
                (position, arm.target)
            };
            edges.push((endpoints, value));
        }
        if let Some(cross) = cross {
            // Match exact ZX reconstruction: clear stale crossing
            // centers even when the last supported arm cancelled.
            if center & cross {
                center = center ^ cross;
            }
            if crosses {
                center = center | cross;
            }
        }
        LocalPauliSurface {
            position,
            center,
            port: variant.kind.is_port(),
            edges,
        }
    }
}
fn sort_positions(
    positions: &mut Vec<[i32; 3]>,
    diagram: &mut bloq_utils::boolean::BooleanDecisionDiagram,
) -> Result<(), BlockGraphError> {
    crate::CancellationToken::checkpoint()?;
    let incidences = positions.len();
    diagram.charge(incidences.saturating_mul(incidences.max(1).ilog2() as usize + 2))?;
    // Positions concatenate sorted runs, which the stable sort merges.
    positions.sort();
    positions.dedup();
    crate::CancellationToken::checkpoint()?;
    Ok(())
}

#[cfg(test)]
fn assert_shared_fragments(
    plan: &mut GuardedReadoutPlan,
    owners: &BTreeMap<[i32; 3], usize>,
) -> (BTreeSet<usize>, usize) {
    let mut used = BTreeSet::new();
    let mut sites = 0;
    for surface in 0..plan.surfaces.len() {
        let query = &plan.surfaces[surface];
        let mut expected = BTreeSet::new();
        if query.row.active != ZERO {
            for (column, original) in plan.columns.iter().enumerate() {
                if [2 * column, 2 * column + 1]
                    .into_iter()
                    .any(|bit| plan.coordinates.get(&query.row, bit) != ZERO)
                {
                    let position = original.source_position();
                    expected.insert((owners[&position], position));
                }
            }
        }
        let mut actual = Vec::new();
        for id in plan.query_fragments(surface).to_vec() {
            used.insert(id);
            let (representative, positions) = plan.query_fragment(id);
            let owner = owners[positions.first().expect("a fragment has physical support")];
            assert_eq!(
                std::mem::discriminant(&plan.surfaces[surface].kind),
                std::mem::discriminant(&plan.surfaces[representative].kind)
            );
            assert_eq!(
                plan.surfaces[surface].activation(),
                plan.surfaces[representative].activation()
            );
            for &position in positions.iter() {
                assert_eq!(owners[&position], owner);
                actual.push((owner, position));
                for column in plan.local[&position]
                    .iter()
                    .flat_map(LocalTopology::columns)
                {
                    for bit in [2 * column, 2 * column + 1] {
                        assert_eq!(
                            plan.coordinates.get(&plan.surfaces[surface].row, bit),
                            plan.coordinates
                                .get(&plan.surfaces[representative].row, bit)
                        );
                    }
                }
                let position = IVec3::from_array(position);
                assert_eq!(
                    plan.local_cases(surface, position, ONE).unwrap(),
                    plan.local_cases(representative, position, ONE).unwrap()
                );
            }
        }
        assert_eq!(
            actual,
            expected.iter().copied().collect::<Vec<_>>(),
            "surface {surface}: exact original owner/site order without overlap"
        );
        assert_eq!(
            plan.support_sites(surface),
            expected.iter().map(|&(_, position)| position).collect()
        );
        sites += expected.len();
    }
    (used, sites)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PauliString;
    use crate::{GalleryItem, GuardedSurfaceSpace, ModuleCertificationLimits};
    use bloq_utils::boolean::DECISION_TRUE as ONE;

    #[test]
    fn fixed_site_pruning_preserves_all_dependency_reasons_and_tight_image_limits() {
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut saved = 0;
        let mut limited = 0;
        for item in [
            GalleryItem::THTH,
            GalleryItem::TWithPreparedY,
            GalleryItem::PhaseGradientK4,
            GalleryItem::TGateStructuralBranch,
            GalleryItem::ThreeBitAdder,
        ] {
            let graph = item.build().materialize_root_graph().unwrap();
            for limit in [0, 1, limits.max_guarded_domain_size] {
                let run = |prune| {
                    let mut plan = graph.plan_local_readouts(limits).unwrap();
                    plan.case_limit = limit;
                    let before = plan.topology.diagram.steps();
                    let result = plan
                        .action_dependencies_impl(prune)
                        .map_err(|e| e.to_string());
                    (result, plan.topology.diagram.steps() - before)
                };
                let (actual, steps) = run(true);
                let (reference, full) = run(false);
                assert_eq!(actual, reference);
                if actual.is_err() {
                    assert!(limit <= 1);
                    limited += 1;
                } else {
                    saved += full - steps;
                }
            }
        }
        assert!(saved > 0 && limited > 0);
    }

    #[test]
    fn constant_action_dependencies_do_not_scan_unrelated_boolean_nodes() {
        let source = crate::BlockGraph::from_text(
            "BLOG 1.0\nmodule main {\n0: ZXZ [0,0,0]\nm = measure 0\n}",
        )
        .unwrap()
        .flatten()
        .unwrap();
        let limits = ModuleCertificationLimits::DEFAULT;
        let plan = || {
            GuardedSurfaceSpace::new(
                GuardedTopology::new(&source, limits).unwrap(),
                &Default::default(),
                limits,
            )
            .unwrap()
            .plan_readouts()
            .unwrap()
        };
        let mut small = plan();
        let mut large = plan();
        for variable in 100..200 {
            large
                .topology
                .diagram
                .make_node(variable, ZERO, ONE)
                .unwrap();
        }
        let before_small = small.topology.diagram.steps();
        let before_large = large.topology.diagram.steps();
        assert_eq!(
            small.action_dependencies().unwrap(),
            large.action_dependencies().unwrap()
        );
        assert_eq!(
            small.topology.diagram.steps() - before_small,
            large.topology.diagram.steps() - before_large,
        );
    }

    #[test]
    fn uniform_support_gate_only_removes_raw_identity_cases() {
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut pruned = 0;
        let mut repeated = 0;
        let mut constants = 0;
        for item in [GalleryItem::THTH, GalleryItem::ThreeBitAdder] {
            let program = item.build();
            let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
            let graph = linked.graph.fix_shadowed_faces();
            let mut plan = GuardedSurfaceSpace::new(
                GuardedTopology::new(&graph, limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap()
            .plan_readouts()
            .unwrap();
            for surface in 0..plan.surfaces.len() {
                for position in plan
                    .support_sites(surface)
                    .into_iter()
                    .map(IVec3::from_array)
                {
                    let row = &plan.surfaces[surface].row;
                    let mut expected = Vec::new();
                    for variant in &plan.local[&position.to_array()] {
                        let gate = plan
                            .topology
                            .diagram
                            .apply(BooleanOp::And, ONE, variant.guard)
                            .and_then(|gate| {
                                plan.topology
                                    .diagram
                                    .apply(BooleanOp::And, gate, row.active)
                            })
                            .unwrap();
                        if gate == ZERO {
                            continue;
                        }
                        let mut roots = variant
                            .columns()
                            .flat_map(|column| {
                                [
                                    plan.coordinates.get(row, 2 * column),
                                    plan.coordinates.get(row, 2 * column + 1),
                                ]
                            })
                            .collect::<Vec<_>>();
                        let raw_len = roots.len();
                        repeated += usize::from(roots.iter().enumerate().any(|(index, root)| {
                            *root != ZERO && *root != ONE && roots[..index].contains(root)
                        }));
                        constants += usize::from(roots.contains(&ZERO) || roots.contains(&ONE));
                        let support = roots.iter().copied().find(|&root| root != ZERO);
                        let uniform = support.is_none_or(|support| {
                            roots.iter().all(|&root| root == ZERO || root == support)
                        });
                        roots.extend(variant.selector);
                        for (values, guard) in plan.topology.cases(&roots, gate).unwrap() {
                            if uniform && !values[..raw_len].contains(&true) {
                                pruned += 1;
                            } else {
                                expected.push(guard);
                            }
                        }
                    }
                    expected.sort_unstable();
                    let mut actual = plan
                        .local_cases(surface, position, ONE)
                        .unwrap()
                        .into_iter()
                        .map(|case| case.guard)
                        .collect::<Vec<_>>();
                    actual.sort_unstable();
                    assert_eq!(actual, expected);
                }
            }
        }
        assert!(pruned > 0);
        assert!(repeated > 0);
        assert!(constants > 0);
    }

    #[test]
    fn repeated_local_queries_share_images_and_keep_activation_separate() {
        let program = GalleryItem::THTH.build();
        let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
        let graph = linked.graph.fix_shadowed_faces();
        let limits = ModuleCertificationLimits::DEFAULT;
        let mut plan = GuardedSurfaceSpace::new(
            GuardedTopology::new(&graph, limits).unwrap(),
            &linked.sites,
            limits,
        )
        .unwrap()
        .plan_readouts()
        .unwrap();
        let (surface, position) = (0..plan.surfaces.len())
            .find_map(|surface| {
                plan.support_sites(surface)
                    .into_iter()
                    .find(|position| {
                        plan.local[position]
                            .iter()
                            .any(|variant| variant.selector.is_some())
                    })
                    .map(|position| (surface, IVec3::from_array(position)))
            })
            .unwrap();
        let signature = |cases: Vec<GuardedLocalSurface>| {
            cases
                .into_iter()
                .map(|case| {
                    (
                        case.guard,
                        case.surface.center,
                        case.surface.port,
                        case.surface.edges,
                        case.selective,
                    )
                })
                .collect::<Vec<_>>()
        };
        let before = plan.topology.diagram.steps();
        let cold = signature(plan.local_cases(surface, position, ONE).unwrap());
        let cold_work = plan.topology.diagram.steps() - before;
        let before = plan.topology.diagram.steps();
        let warm = signature(plan.local_cases(surface, position, ONE).unwrap());
        assert_eq!(cold, warm);
        assert!(plan.topology.diagram.steps() - before < cold_work);
        assert!(!plan.query_cache.images.is_empty());

        assert!(!plan.topology.variables.is_empty());
        let selected = plan.topology.diagram.make_node(0, ZERO, ONE).unwrap();
        let unselected = plan.topology.diagram.negate(selected).unwrap();
        for (enabled, excluded) in [(selected, unselected), (unselected, selected)] {
            for case in plan.local_cases(surface, position, enabled).unwrap() {
                assert_eq!(
                    plan.topology
                        .diagram
                        .apply(BooleanOp::And, case.guard, excluded)
                        .unwrap(),
                    ZERO
                );
            }
        }
        assert_eq!(
            cold,
            signature(plan.local_cases(surface, position, ONE).unwrap())
        );
    }

    fn assert_bulk_matches_single_rows(plan: &GuardedReadoutPlan) {
        let source = &plan.topology.source;
        for arms in source.branch_assignments_up_to(usize::MAX).unwrap() {
            let (zx, values) = crate::graph::shown_branch(plan, &arms).unwrap().unwrap();
            let mut rows = plan.iter_materialized_surfaces(&zx, &values);
            for (i, recipe) in plan.surfaces.iter().enumerate() {
                let single = plan.materialize_surface_with(i, &zx, |guard| {
                    plan.topology.diagram.evaluate(guard, |v| values[v])
                });
                let Some(single) = single.filter(|s| !s.paulis.is_identity()) else {
                    continue;
                };
                let row = rows.next().unwrap();
                let name = match &recipe.kind {
                    GuardedSurfaceKind::Readout { name, .. } => Some(name.as_str()),
                    _ => None,
                };
                assert_eq!(row.measurement_name(), name);
                assert_eq!(row.stabilizer, single);
            }
            assert!(rows.next().is_none());
        }
    }

    #[test]
    fn local_views_and_bulk_rows_match_dense_crossing_reconstruction() {
        let conditional = crate::lower_blog_graph_ast_deferred(
            &crate::parse_blog_program_to_ast(include_str!(
                "../../../docs/fixtures/conditional_cz_strip.blog"
            ))
            .unwrap(),
        )
        .unwrap();
        let programs = [
            GalleryItem::CNOT,
            GalleryItem::CZSpatialH,
            GalleryItem::CZTemporalH,
            GalleryItem::S,
            GalleryItem::THTH,
            GalleryItem::GHZSlideThenGlide,
            GalleryItem::GHZPatchRotations,
            GalleryItem::CCZInjectedAnd,
            GalleryItem::Stability,
        ]
        .into_iter()
        .map(GalleryItem::build)
        .chain([conditional]);
        let limits = ModuleCertificationLimits::DEFAULT;
        for program in programs {
            let linked = crate::flatten_module_definition(&program, program.root(), "").unwrap();
            let graph = linked.graph.fix_shadowed_faces();
            let relation = GuardedSurfaceSpace::new(
                GuardedTopology::new(&graph, limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap();
            let columns = relation.columns.clone();
            let local = relation.local.clone();
            // Planning can compact and renumber the diagram owning these guards.
            let original = relation.topology.diagram.clone();
            let mut plan = relation.plan_readouts().unwrap();
            assert_bulk_matches_single_rows(&plan);
            for surface in 0..plan.surfaces.len() {
                for position in plan
                    .support_sites(surface)
                    .into_iter()
                    .map(IVec3::from_array)
                {
                    for case in plan.local_cases(surface, position, ONE).unwrap() {
                        let witness = plan.topology.witness(case.guard).unwrap().unwrap();
                        let evaluate = |root| {
                            plan.topology.diagram.evaluate(root, |variable| {
                                witness.get(&variable).copied().unwrap_or(false)
                            })
                        };
                        let variant = local[&position.to_array()]
                            .iter()
                            .find(|variant| {
                                original.evaluate(variant.guard, |variable| {
                                    witness.get(&variable).copied().unwrap_or(false)
                                })
                            })
                            .unwrap();
                        let zx = &variant.zx;
                        let row = &plan.surfaces[surface].row;
                        let mut dense = PauliString::new(zx.total_ids());
                        for (&column, &index) in &columns {
                            let value = Pauli::from_xz(
                                evaluate(plan.coordinates.get(row, 2 * index)),
                                evaluate(plan.coordinates.get(row, 2 * index + 1)),
                            );
                            match column {
                                SurfaceColumn::Node(at) if at == position.to_array() => {
                                    dense.set(variant.node, value)
                                }
                                SurfaceColumn::Edge(source, target)
                                    if source == position.to_array() =>
                                {
                                    // A column can belong to another guarded local topology.
                                    let Some(target) = zx.node_at(IVec3::from_array(target)) else {
                                        continue;
                                    };
                                    let target = target.id;
                                    let Some(edge) = zx.edge_between(variant.node, target) else {
                                        continue;
                                    };
                                    let value = if edge.hadamard && variant.node > target {
                                        value.flip()
                                    } else {
                                        value
                                    };
                                    dense.set(edge.id, value);
                                    dense.set(zx.edge_id(target, variant.node).unwrap(), value);
                                }
                                _ => {}
                            }
                        }
                        zx.reconstruct_raw_centers(&mut dense);
                        let expected = zx.materialize_stabilizer_with_sign(dense, false);
                        assert_eq!(
                            case.surface.node_pauli(position),
                            expected.node_pauli(position)
                        );
                        assert_eq!(
                            case.surface.port_pauli(position),
                            expected.port_pauli(position)
                        );
                        assert_eq!(case.surface.edges.len(), expected.interior_edges.len());
                        assert_eq!(
                            case.surface.edges().collect::<crate::FxHashMap<_, _>>(),
                            expected.interior_edges
                        );
                        let local_variant = plan.local[&position.to_array()]
                            .iter()
                            .find(|variant| evaluate(variant.guard))
                            .unwrap();
                        assert_eq!(case.selective, local_variant.selector.map(evaluate));
                        assert!(case.surface.edges.len() <= 6);
                    }
                }
            }
        }
    }

    #[test]
    fn shared_fragments_cover_complete_native_coefficients_after_collection() {
        let conditional = crate::lower_blog_graph_ast_deferred(
            &crate::parse_blog_program_to_ast(include_str!(
                "../../../docs/fixtures/conditional_cz_strip.blog"
            ))
            .unwrap(),
        )
        .unwrap();
        for (gallery, source) in [
            GalleryItem::PhaseGradientK4,
            GalleryItem::CZSpatialH,
            GalleryItem::ThreeBitAdder,
        ]
        .map(|gallery| (Some(gallery), gallery.build()))
        .into_iter()
        .chain([(None, conditional)])
        {
            let linked = crate::flatten_module_definition(&source, source.root(), "").unwrap();
            let limits = ModuleCertificationLimits::DEFAULT;
            let mut plan = GuardedSurfaceSpace::new(
                GuardedTopology::new(&linked.graph.fix_shadowed_faces(), limits).unwrap(),
                &linked.sites,
                limits,
            )
            .unwrap()
            .plan_readouts()
            .unwrap();
            let mut scope_ids = std::collections::HashMap::new();
            // Ownership ids follow the first site in lexicographic order.
            let owners = plan
                .local
                .keys()
                .copied()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .map(|position| {
                    let path = linked
                        .sites
                        .get(&IVec3::from_array(position))
                        .map_or("", |site| site.instance_path.as_str());
                    let next = scope_ids.len();
                    (position, *scope_ids.entry(path).or_insert(next))
                })
                .collect();
            let mut visited = BTreeSet::new();
            let mut original_sites = 0;
            for _ in 0..2 {
                let (used, sites) = assert_shared_fragments(&mut plan, &owners);
                visited.extend(used);
                original_sites += sites;
                plan.collect_garbage(std::iter::empty());
            }
            if gallery == Some(GalleryItem::ThreeBitAdder) {
                let shared_sites = visited
                    .into_iter()
                    .map(|id| plan.query_fragment(id).1.len())
                    .sum::<usize>();
                assert!(
                    shared_sites * 2 < original_sites,
                    "complete query overlap is reused"
                );
            }
        }
    }
}
